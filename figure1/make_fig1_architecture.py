import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams['font.family']='DejaVu Sans'
NAVY='#1f3a5f'; SUB='#2f4f74'; BG='#eef1f6'; DASH='#5a7fa8'
fig=plt.figure(figsize=(6.8,10.0)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,100); ax.set_ylim(0,147); ax.axis('off')
def box(x,y,w,h,t1,t2=None,fill='white',lw=1.6):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1.2',fc=fill,ec=NAVY,lw=lw))
    if t2:
        ax.text(x+w/2,y+h*0.64,t1,ha='center',va='center',fontsize=11.5,color='#14243a')
        ax.text(x+w/2,y+h*0.28,t2,ha='center',va='center',fontsize=10,color=SUB)
    else: ax.text(x+w/2,y+h/2,t1,ha='center',va='center',fontsize=11.5,color='#14243a')
def arr(x1,y1,x2,y2,dashed=False,col=NAVY):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=13,color=col,lw=1.6,ls='--' if dashed else '-'))
# background stage panel
ax.add_patch(FancyBboxPatch((4,30),62,92,boxstyle='round,pad=0,rounding_size=1.5',fc=BG,ec='none'))
W=56; X=7
box(X,129,W+30,11,'Scaled history at origin t','x(1), …, x(t)   (scaling fitted on training months)')
ax.text(5,119.5,'SSA STAGE',fontsize=8.5,color='#6b7f99')
box(X,106,W,11,'Causal SSA on the full history','K = 12; trend {1} / 4-month pair {2,3} / residual')
arr(X+W/2,129,X+W/2,117.3)
box(X,91,W,11,'Six SSA summary features','(mean, SD of each component, last 6 months)')
arr(X+W/2,106,X+W/2,102.3)
ax.text(5,88,'VARIATIONAL STAGE',fontsize=8.5,color='#6b7f99')
box(X,75,W,11,'Variational encoder (J = 4)','μ, log σ²  →  latent z')
arr(X+W/2,91,X+W/2,86.3)
box(X,59,W,11,'Broadcast z and concatenate','with look-back window x(t−5), …, x(t)')
arr(X+W/2,75,X+W/2,70.3)
ax.text(5,56,'TEMPORAL STAGE',fontsize=8.5,color='#6b7f99')
box(X,43,W,11,'Bidirectional LSTM (H = 16)','(within the observed window)')
arr(X+W/2,59,X+W/2,54.3)
box(X,31.5,W,8.5,r'Neural estimate  $\hat{x}^{\mathrm{NN}}_{t+1}$')
arr(X+W/2,43,X+W/2,40.3)
# SSA-R branch
box(70,91,25,26,'',None,fill='white')
ax.texts[-1].remove() if False else None
ax.text(82.5,108,'Recurrent',ha='center',fontsize=11,color='#14243a')
ax.text(82.5,103.3,'SSA forecast',ha='center',fontsize=11,color='#14243a')
ax.text(82.5,97.8,'rank r = 3',ha='center',fontsize=9.5,color=SUB)
ax.text(82.5,94.0,r'$\hat{x}^{\mathrm{SSA}}_{t+1}$',ha='center',fontsize=10,color=SUB)
arr(X+W,111.5,70,108,col=DASH,dashed=True)
# fuse
box(X,14,W+30,12,r'Blend:  $\lambda\,\hat{x}^{\mathrm{SSA}}_{t+1} + (1-\lambda)\,\hat{x}^{\mathrm{NN}}_{t+1}$','λ ∈ {0, 0.1, …, 1} chosen per origin on the 6-month validation window')
arr(X+W/2,31.5,X+W/2,26.3)
ax.plot([82.5,82.5],[91,26.3],ls='--',color=DASH,lw=1.6); arr(82.5,30,82.5,26.3,col=DASH)
box(X+10,2,W+10,8.5,r'One-step-ahead forecast  $\hat{x}_{t+1}$',fill='#dbe6f2',lw=2.4)
arr(X+W/2+15,14,X+W/2+15,10.8)
ax.text(50,-3.5,'Training objective: forecasting MSE + β·KL divergence (β = 0.01, warm-up 50 epochs)',ha='center',fontsize=9.5,color=SUB)
ax.set_ylim(-6,147)
fig.savefig('fig1_architecture.png', dpi=400)
