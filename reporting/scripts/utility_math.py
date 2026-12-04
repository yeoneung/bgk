"""Finite-ensemble observable risk, independent of fitting and CUDA."""
import hashlib
import numpy as np

def seed(*parts):
    return int.from_bytes(hashlib.sha256((':'.join(map(str,('consolidated-20261119',)+parts))).encode()).digest()[:8],'little')%(2**63)

def risk(u,v,ma,rb,R):
    n=len(u);mu=float(u.mean());mv=float(v.mean());vu=float(u.var(ddof=1));vv=float(v.var(ddof=1))
    bias=(mu-mv)**2-vu/n-vv/n;target=vv/16
    mm=ma@u/n;rr=rb@v/n;qu=(ma@(u*u)-n*mm*mm)/(n-1);pv=(rb@(v*v)-n*rr*rr)/(n-1)
    ratio=((mm-rr)**2-qu/n-pv/n+qu/R)/(pv/16)
    return dict(reference_mean=mv,model_mean=mu,model_variance=vu,reference_variance=vv,bias_squared_estimate=bias,reference16_MSE=target,model_MSE=bias+vu/R,risk_ratio=(bias+vu/R)/target,lower05=float(np.quantile(ratio,.05)),upper95=float(np.quantile(ratio,.95))),ratio

def gc_exact(v0,rate,t):
    v=v0.astype(float);m=v.mean(0);s2=np.mean((v-m)**2);k=np.sum(v*v,axis=1)/2;a=np.exp(-rate*t);p=1-a;n=len(v)
    return dict(velocity_drift=3*s2/n*(1-a*a),energy_drift=(p*(s2*np.sum(m*m)+1.5*s2*s2)+p*a*k.var())/n)
