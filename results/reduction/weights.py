# ================================================================================
#  weights.py -- Saddle weights, Stokes degeneracy, and endpoint exponent
#  (sec:saddles and sec:further of paper/companion.tex). Run time: ~1 s.
# ================================================================================
#  PURPOSE
#    Numerical verification (30+ digits internally) of the closed-form saddle
#    data at five values of r = betatilde/betatilde_c, at q_f = 10, hbar = 1:
#
#    (a) Re F(N1) = Re F(N2) = (4 pi^2/hbar)(1 - 2 w^3)      [V pair]
#    (b) Re F(N3) = Re F(N4) = 4 pi^2/hbar, r-independent     [HH pair]
#        -> reproduces CN Eq. (3.2) and the FLT weights e^{+-12pi^2/(hbar Lambda)}
#           at the Dirichlet point r=0.
#    (c) Im F(N1) = Im F(N4) and Im F(N2) = Im F(N3) EXACTLY for every r:
#        the Stokes condition Im F equal within each collision pair
#        holds identically -> the whole real-betatilde family lies ON a Stokes
#        line. Analytic reason: with A, q_f real the pair members are complex
#        conjugates in the X-plane, so S_- = conj(S_+), and C(betatilde) is
#        purely imaginary.
#    (d) Endpoint ("arc") exponent Re F(0) = -q_f(q_f - 12 pi^2 bt)/(2 bt hbar)
#        (eq:arc) = CN Eq. (3.1).
#
#  SADDLE DICTIONARY (CN Eqs. 2.30-2.31; eq:saddlesgeneral):
#    N1,N2 = +-sqrt(q_f-1) + i(1-2r)   Vilenkin-type, qbar(0) = 4r(1-r) != 0
#    N3,N4 = -+sqrt(q_f-1) - i         Hartle-Hawking, qbar(0) = 0, r-independent
#    Collision N1=N4 (and N2=N3) at r=1. Pole of S_eff at N = -i r.
# ================================================================================
import mpmath as mp
mp.mp.dps = 40
pi = mp.pi

# CN tilde units. alpha=-6 pi^2 i, beta = -i*bt.  hbar = H^2.
def Seff(N, bt, qf):
    al = -6*pi**2*1j; be = -1j*bt
    num = ( pi**2*(N**4 - 6*N**2*(qf-2) - 3*qf**2)
           - be*( 6*pi**2*al*(qf - N**2) + 12*pi**4*N*(N**2 - 3*qf + 3) + al**2*N ) )
    return num/(2*(N - 3*pi**2*be))

def F(N, bt, qf, hb): return 1j*Seff(mp.mpc(N), bt, qf)/hb

qf = 10; s = mp.sqrt(qf-1); btc = 1/(3*pi**2)
print("btc =", float(btc))
for r in [0.3, 0.7, 1.0, 1.2, 1.7]:
    bt = r*btc; w = 1-3*pi**2*bt
    N1 = s + 1j*(1-6*pi**2*bt); N2 = -s + 1j*(1-6*pi**2*bt)
    N3 = -1j - s; N4 = -1j + s
    hb = 1
    fs = [F(N,bt,qf,hb) for N in (N1,N2,N3,N4)]
    pred_V  = 4*pi**2*(1-2*w**3)
    pred_HH = 4*pi**2
    print(f"bt/btc={r}: ReF(N1)={float(fs[0].real):.6f} predV={float(pred_V):.6f} | "
          f"ReF(N4)={float(fs[2+1].real):.6f} predHH={float(pred_HH):.6f} | "
          f"ReF(N2)={float(fs[1].real):.6f} ReF(N3)={float(fs[2].real):.6f}")
    # Stokes condition: Im F equal within pair (N1,N4) and (N2,N3)?
    print(f"   ImF: N1={float(fs[0].imag):.6f} N4={float(fs[3].imag):.6f} "
          f"N2={float(fs[1].imag):.6f} N3={float(fs[2].imag):.6f}")
    # endpoint (arc) weight, CN (3.1):
    print(f"   ReF(0)={float(F(1e-30,bt,qf,hb).real):.4f}  pred={-float(qf*(qf-12*pi**2*bt)/(2*bt)):.4f}")
