import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def tf_sat(tf,k1=1.2,b=0.75,dl=None,avgdl=None):
    if dl is None:
        K=k1
    else:
        K=k1*(1-b+b*dl/avgdl)
    if tf==0:
        return 0.0
    return tf*(k1+1)/(tf+K)


def a2():
    print("===== A2 =====")
    k1=1.2
    borne=k1+1
    print(f"{'tf':<5}{'TF sature':<12}{'gain':<10}{'% borne':<8}")
    prec=0.0
    for tf in [1,2,3,5,10,20,50]:
        v=tf_sat(tf,k1)
        print(f"{tf:<5}{v:<12.4f}{v-prec:<+10.4f}{100*v/borne:<8.1f}")
        prec=v
    print()


def a3():
    print("===== A3 =====")
    tfs=list(range(0,31))
    plt.figure(figsize=(8,5))
    for k1 in [0.5,1.2,2.0,10]:
        ys=[tf_sat(t,k1) for t in tfs]
        ligne,=plt.plot(tfs,ys,label=f"k1={k1}")
        plt.axhline(k1+1,linestyle="--",linewidth=0.8,color=ligne.get_color())
    plt.plot(tfs,tfs,color="black",linestyle=":",label="TF brut (y=tf)")
    plt.ylim(0,12)
    plt.xlabel("tf")
    plt.ylabel("TF_sat")
    plt.title("TF saturé de BM25 (|D| = avgdl)")
    plt.legend()
    plt.savefig("a3_saturation.png",dpi=120)
    plt.close()
    print("figure : a3_saturation.png")
    print("k1=0.01 :",[round(tf_sat(t,0.01),4) for t in [1,2,5,10,30]])
    print()


def a4():
    print("===== A4 =====")
    k1=1.2
    K=k1
    borne=k1+1
    for p in [0.5,0.9]:
        tf=K*p/(1-p)
        v=tf_sat(tf,k1)
        print(f"p={p} -> tf = K*p/(1-p) = {tf:.4f} -> TF_sat = {v:.4f} = {v/borne:.4f} x borne")
    print()


def a5():
    print("===== A5 =====")
    for dl in [50,100,200]:
        K=1.2*(1-0.75+0.75*dl/100)
        v=tf_sat(3,1.2,0.75,dl,100)
        print(f"|D|={dl:<4} K_D={K:.4f} TF_sat(3)={v:.4f} ({100*v/2.2:.1f}% de la borne)")
    print()


if __name__=="__main__":
    a2()
    a3()
    a4()
    a5()
