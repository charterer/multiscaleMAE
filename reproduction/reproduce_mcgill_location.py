"""Reproduce the original and estimated-time-exclusion McGill location models.
Run with the path to Source Data 3-6.zip as the sole command-line argument.
Requires numpy.
"""
import zipfile,csv,io,sys
z=zipfile.ZipFile(sys.argv[1])
read=lambda key:list(csv.DictReader(io.StringIO(z.read(key).decode('utf-8-sig'))))
import numpy as np
from math import erfc,sqrt,exp
def cox(T,E,X):
 X=np.array(X,dtype=float);t=np.array(T,float);e=np.array(E,int)
 std=X.std(0);X=(X-X.mean(0))/std
 ii=np.argsort(-t);X,t,e=X[ii],t[ii],e[ii];S=X[e==1].sum(0);events=np.where(e==1)[0]
 a=(t[None,:]>=t[events,None]).astype(float)
 for i in events[np.unique(t[events],return_index=True)[1]]:
  b=(t==t[i])&(e==1)
  if b.sum()>1:a[t[events]==t[i]]-=np.outer(np.arange(b.sum())/b.sum(),b)
 v=np.zeros(len(S))
 for k in range(100):
  ex=a*np.exp(X@v)[None,:];w=ex/ex.sum(1,keepdims=True); mu=w@X
  V=X.T@(w.sum(0)[:,None]*X)-mu.T@mu
  dv=np.linalg.solve(V,S-mu.sum(0));v+=dv/max(1.,abs(X@dv).max()/1.5)
  if np.max(abs(dv))<1e-10:break
 else:raise Exception(k)
 b=v/std;cov=np.linalg.inv(V)/np.outer(std,std);ll=S@v-np.log(ex.sum(1)).sum()
 return b,cov,ll
def report(x,s):
 return np.array([exp(x),exp(x-1.9599639845*s),exp(x+1.9599639845*s),erfc(abs(x/s)/sqrt(2))])
def check(c,i=-1,scale=1):return report(c[0][i]*scale,sqrt(c[1][i,i])*scale)
def mc(R,keys):return cox([x['os_days'] for x in R],[x['os_event'] for x in R],[[x[k] for k in keys] for x in R])

R=read('Karimi/Fig7_Patient_burdens.csv')
est={r['patient_id']for r in read('Revision_3_6/Survival_time_flags.csv')if r['estimated_survival_time']=='1'}
k=['age','sex','mgmt'];L=['high_inside_L2','high_outside_L2','high_unmapped']
C=[r for r in R if all(r[v]for v in k)]
assert len(C)==83
writer=csv.writer(sys.stdout)
writer.writerow(['sample','n','location','SD_in_88','hr_per_SD','lower95','upper95','p','Wald_p_equal_absolute_change'])
for subset,samp in [(C,'main'),([r for r in C if r['patient_id'] not in est],'exclude_estimated')]:
 c=mc(subset,k+L)
 p=report(c[0][3]-c[0][4],np.sqrt(c[1][3,3]+c[1][4,4]-2*c[1][3,4]))[-1]
 for i,key in enumerate(L[:2]):
  sd=np.std([float(x[key])for x in R],ddof=1)
  writer.writerow([samp,len(subset),key,sd,*check(c,3+i,sd),p])
