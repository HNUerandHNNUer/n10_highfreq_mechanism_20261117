"""Intrinsic spherical Q finite-element derivatives; no elastic constants fitted.

Q is the existing interchain r_loc=3 measurement at every bead. Each spherical
Delaunay triangle transports its three Q tensors to its normalized barycentre;
linear finite-element derivatives use sphere log-map coordinates in length units.
This is a discrete derivative stencil, not a regression model of the dynamics.
"""
import hashlib,json
import numpy as np
from scipy.spatial import cKDTree,ConvexHull
from unified_exact_kernel import njit
from unified_local_order import METHOD_ID as Q_ID
METHOD=dict(version='intrinsic_Q_triangle_FE_v1',Q_definition=Q_ID,r_loc=3.,mesh='all bead radial directions; spherical convex hull/Delaunay',area='exact spherical triangle solid angle times R^2',transport='shortest-geodesic Levi-Civita',derivative='three-node unwrapped nematic angle finite element in face-centred sphere log coordinates; separate Q component derivative',S_min=1e-4,shape_sine_min=1e-6,max_face_angle=np.pi/2,winding='reject nonzero doubled-phase triangle winding',gradient_clipping=None,units='sigma^-2 for squared gradients; no Frank K coefficients',squared_bins=np.r_[0,np.geomspace(1e-8,100,61),np.inf].tolist(),S_bins=np.linspace(0,1,21).tolist(),distance_bins=[0,2,4,6,8,10,14,20,float('inf')])
METHOD_ID=hashlib.sha256(json.dumps(METHOD,sort_keys=True).encode()).hexdigest()
def basis(u,angle=0.):
 e=np.eye(3)[np.argmin(np.abs(u),axis=-1)];e-=np.sum(e*u,axis=-1)[...,None]*u;e/=np.linalg.norm(e,axis=-1)[...,None];f=np.cross(u,e)
 return np.cos(angle)*e+np.sin(angle)*f,-np.sin(angle)*e+np.cos(angle)*f

@njit(cache=True,fastmath=False)
def q_accumulate(u,t,indices,offsets):
 n=len(u);Q=np.full((n,3,3),np.nan);S=np.full(n,np.nan);neighbors=np.zeros(n,np.int64);chains=np.zeros(n,np.int64);invalid=np.zeros(n,np.int64)
 for i in range(n):
  a=np.argmin(np.abs(u[i]));e=np.zeros(3);e[a]=1.;e-=u[i]*u[i,a];e/=np.sqrt(np.sum(e*e));f=np.cross(u[i],e);q1=0.;q2=0.;last=-1
  for k in range(offsets[i],offsets[i+1]):
   j=indices[k]
   if j//30==i//30:continue
   den=1+np.dot(u[i],u[j])
   if den<=1e-10:invalid[i]+=1;continue
   v=t[j]-np.dot(t[j],u[i])/den*(u[j]+u[i]);x=np.dot(v,e);y=np.dot(v,f);norm=x*x+y*y
   if norm<=1e-20:invalid[i]+=1;continue
   q1+=(x*x-y*y)/norm;q2+=2*x*y/norm;neighbors[i]+=1
   if j//30!=last:chains[i]+=1;last=j//30
  if neighbors[i]>=3 and chains[i]>=2:
   q1/=neighbors[i];q2/=neighbors[i];S[i]=min(1.,np.sqrt(q1*q1+q2*q2))
   for j in range(3):
    for k in range(3):Q[i,j,k]=q1*(e[j]*e[k]-f[j]*f[k])+q2*(e[j]*f[k]+f[j]*e[k])
 return Q,S,neighbors,chains,invalid

def local_q(u,t,R):
 if 3/R>=np.pi:raise ValueError('Q neighborhood reaches antipode')
 hood=cKDTree(u).query_ball_point(u,2*np.sin(3/(2*R)),workers=1,return_sorted=True)
 offsets=np.r_[0,np.cumsum([len(a) for a in hood])].astype(np.int64);ids=np.concatenate(hood).astype(np.int64)
 return q_accumulate(u,t,ids,offsets)

def derivative(u,Q,R,faces=None,basis_angle=0.):
 if faces is None:faces=ConvexHull(u).simplices
 v=u[faces];c=v.sum(axis=1);c/=np.linalg.norm(c,axis=1)[:,None];e,f=basis(c,basis_angle)
 dot=np.einsum('fvi,fi->fv',v,c);den=1+dot
 pe=e[:,None,:]-np.einsum('fi,fvi->fv',e,v)[:,:,None]/den[:,:,None]*(c[:,None,:]+v)
 pf=f[:,None,:]-np.einsum('fi,fvi->fv',f,v)[:,:,None]/den[:,:,None]*(c[:,None,:]+v)
 q1=np.einsum('fvi,fvij,fvj->fv',pe,Q[faces],pe);q2=np.einsum('fvi,fvij,fvj->fv',pe,Q[faces],pf)
 tangent=v-dot[:,:,None]*c[:,None,:];sn=np.linalg.norm(tangent,axis=2);angle=np.arctan2(sn,dot);scale=R*np.divide(angle,sn,out=np.ones_like(angle),where=sn>1e-14)
 X=np.einsum('fvi,fi->fv',tangent,e)*scale;Y=np.einsum('fvi,fi->fv',tangent,f)*scale
 dx1=X[:,1]-X[:,0];dy1=Y[:,1]-Y[:,0];dx2=X[:,2]-X[:,0];dy2=Y[:,2]-Y[:,0];det=dx1*dy2-dy1*dx2
 shape=np.abs(det)/np.sqrt((dx1*dx1+dy1*dy1)*(dx2*dx2+dy2*dy2));safe=np.where(np.abs(det)>1e-30,det,np.nan)
 def grad(q):
  gx=((q[:,1]-q[:,0])*dy2-(q[:,2]-q[:,0])*dy1)/safe;gy=(dx1*(q[:,2]-q[:,0])-dx2*(q[:,1]-q[:,0]))/safe
  return q[:,0]-gx*X[:,0]-gy*Y[:,0],gx,gy
 a,ax,ay=grad(q1);b,bx,by=grad(q2);S2=a*a+b*b
 z=q1+1j*q2
 # Lift the headless angles only within a zero-winding triangle. The angle
 # finite element differentiates unit directions without amplitude-gradient bias.
 phase=.5*np.angle(z[:,0])[:,None]+.5*np.angle(z*z[:,0,None].conj())
 theta,gx,gy=grad(phase)
 with np.errstate(divide='ignore',invalid='ignore'):
  splay=(-np.sin(theta)*gx+np.cos(theta)*gy)**2;bend=(np.cos(theta)*gx+np.sin(theta)*gy)**2
 w=np.angle(z[:,1]*z[:,0].conj())+np.angle(z[:,2]*z[:,1].conj())+np.angle(z[:,0]*z[:,2].conj())
 num=np.abs(np.einsum('fi,fi->f',v[:,0],np.cross(v[:,1],v[:,2])));dd=1+np.einsum('fi,fi->f',v[:,0],v[:,1])+np.einsum('fi,fi->f',v[:,1],v[:,2])+np.einsum('fi,fi->f',v[:,2],v[:,0]);area=2*np.arctan2(num,dd)*R*R
 reason=np.zeros(len(faces),np.int8)
 reason[~np.all(np.isfinite(q1+q2),axis=1)]=1
 reason[(reason==0)&((np.min(q1*q1+q2*q2,axis=1)<METHOD['S_min']**2)|(S2<METHOD['S_min']**2))]=2
 reason[(reason==0)&((shape<METHOD['shape_sine_min'])|(np.max(angle,axis=1)>METHOD['max_face_angle']))]=3
 reason[(reason==0)&(np.abs(w)>np.pi)]=4
 reason[(reason==0)&(~np.isfinite(splay+bend))]=5
 ok=reason==0
 assert abs(area.sum()/(4*np.pi*R*R)-1)<1e-8,'sphere mesh area mismatch'
 return dict(centers=c,faces=faces,area=area,valid=ok,reason=reason,splay_squared=splay,bend_squared=bend,Q_gradient_squared=2*(ax*ax+ay*ay+bx*bx+by*by),orientation_gradient_squared=gx*gx+gy*gy,S_face=np.sqrt(S2),S_interpolation_out_of_range=(S2>1+1e-10))

def measure(u,t,R,defects):
 Q,S,n,c,bad=local_q(u,t,R);d=derivative(u,Q,R);ok=d['valid'];area=d['area'];valid_area=area[ok].sum();allarea=area.sum()
 metrics=['splay_squared','bend_squared','Q_gradient_squared'];stats=dict(total_area=float(allarea),valid_area=float(valid_area),valid_area_fraction=float(valid_area/allarea),faces=len(ok),valid_faces=int(ok.sum()),Q_valid_centers=int(np.isfinite(S).sum()),director_valid_centers=int((S>=METHOD['S_min']).sum()),centers=len(u),reason_counts={str(k):int(v) for k,v in zip(*np.unique(d['reason'],return_counts=True))})
 for key in metrics:
  aok=ok if key!='Q_gradient_squared' else np.isfinite(d[key]);ar=float(area[aok].sum());su=float(np.sum(area[aok]*d[key][aok]));stats[key]=su/ar if ar else None;stats[key+'_area_sum']=su;stats[key+'_valid_area']=ar
 stats['bend_fraction']=stats['bend_squared']/(stats['bend_squared']+stats['splay_squared']) if valid_area and stats['bend_squared']+stats['splay_squared']>0 else None
 stats['identity_max_abs']=float(np.max(np.abs(d['splay_squared'][ok]+d['bend_squared'][ok]-d['orientation_gradient_squared'][ok]))) if ok.any() else None
 hist={key:dict(area=np.histogram(d[key][ok],METHOD['squared_bins'],weights=area[ok])[0].tolist(),count=np.histogram(d[key][ok],METHOD['squared_bins'])[0].tolist()) for key in metrics}
 joint={key:np.histogram2d(d['S_face'][ok],d[key][ok],bins=[METHOD['S_bins'],METHOD['squared_bins']],weights=area[ok])[0].tolist() for key in metrics[:2]}
 profile=[]
 if defects:
  pos=np.array([[v[k] for k in ['x','y','z']] for v in defects]);pos/=np.linalg.norm(pos,axis=1)[:,None];charge=np.array([v['double_charge'] for v in defects]);_,near=cKDTree(pos).query(d['centers']);dist=R*np.arccos(np.clip(np.sum(pos[near]*d['centers'],axis=1),-1,1));bins=np.searchsorted(METHOD['distance_bins'],dist,side='right')-1
  for q in np.unique(charge):
   for b in range(len(METHOD['distance_bins'])-1):
    m=(charge[near]==q)&(bins==b);valid=m&ok;r=dict(double_charge=int(q),distance_bin=b,total_area=float(area[m].sum()),valid_area=float(area[valid].sum()),faces=int(m.sum()),valid_faces=int(valid.sum()))
    for key in metrics:r[key+'_area_sum']=float(np.sum(area[valid]*d[key][valid]))
    profile.append(r)
 return stats,hist,joint,profile,(S,n,c,bad)
