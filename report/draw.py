"""CPU figure path. Uses only saved measurements and frames from the six supplied MP4s."""
import json
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from verify import ROOT, A, B, E, compute, load, rows

D=ROOT/'figures'
BLUE='#14577C'
ORANGE='#AD4619'
TEAL='#007566'
MUTED='#637784'
INK='#1F3445'
GRID='#D5E0E5'
fontfile=Path(fm.findfont(fm.FontProperties(family=['Noto Sans CJK SC','Noto Sans SC','Noto Sans CJK JP']),fallback_to_default=False))
fm.fontManager.addfont(str(fontfile))
plt.rcParams.update({'font.family':[fm.FontProperties(fname=str(fontfile)).get_name(),'DejaVu Sans'],
    'font.size':8.0, 'text.color':INK, 'axes.labelcolor':INK,'xtick.color':MUTED,
    'ytick.color':MUTED, 'axes.spines.top':False, 'axes.spines.right':False,
    'axes.spines.left':False, 'axes.edgecolor':GRID, 'axes.linewidth':.6,
    'xtick.major.size':0, 'ytick.major.size':0, 'axes.axisbelow':True, 'grid.color':GRID,
    'grid.linewidth':.5, 'legend.frameon':False,'axes.unicode_minus':False,'mathtext.fontset':'stix',
    'xtick.labelsize':7.7,'ytick.labelsize':7.7,'legend.fontsize':8})


def finish(fig,name):
    fig.savefig(D/(name+'.png'),dpi=460,facecolor='white',pad_inches=.015)
    plt.close(fig)


def gains(s):
    fig,ax=plt.subplots(figsize=(3.36,1.83))
    fig.subplots_adjust(left=.175,right=.94,bottom=.18,top=.78)
    y=np.arange(4,0,-1)
    for key,offset,color,name in [('P2-P3',.19,BLUE,r'$\pi_0$   P2 → P3'),('F2-F3',-.19,ORANGE,'OpenVLA   F2 → F3')]:
        x=[v['gained']-v['lost'] for v in s['contrasts'][key]['by_task']]
        rects=ax.barh(y+offset,x,height=.29,color=color,label=name)
        for u,v in zip(x,y+offset):
            if u == 0:
                ax.plot(0,v,marker='o',color=BLUE,ms=3)
            ax.text(u+(.25 if u>=0 else -.22),v,('%+d'%u if u else '0'),
                    ha='left' if u>=0 else 'right',va='center',color=color,fontsize=8)
    ax.set_yticks(y,['勺子','茄子','萝卜','方块'],color=INK,fontsize=8.3)
    ax.set_ylim(.55,4.45)
    ax.set_xlim(-2.6,12.4)
    ax.set_xticks([0,3,6,9,12])
    ax.grid(axis='x')
    ax.axvline(0,color=MUTED,linewidth=.7)
    ax.legend(loc='lower left',bbox_to_anchor=(-.17,1.04),ncol=2,handlelength=1.05,
              labelspacing=.2,columnspacing=1.4,handletextpad=.45,borderaxespad=0)
    finish(fig,'net_success')


def curves():
    table=rows(A/'training.csv')
    fig,axes=plt.subplots(1,2,figsize=(6.85,1.78))
    fig.subplots_adjust(left=.063,bottom=.2,right=.98,wspace=.215,top=.80)
    for ax,models,title,yticks in zip(axes,[('P2','P3'),('F2','F3')],
                [r'(a)  $\pi_0$    流匹配均方误差','(b)   OpenVLA    交叉熵'],
                [[.020,.022,.024,.026],[.3,.6,.9,1.2,1.5]]):
        for model,color,style,source in zip(models,[MUTED,TEAL],['--','-'],['纯真实','混合']):
            data=np.array([float(r['loss']) for r in table if r['model']==model])
            assert len(data)==500
            ys=data.reshape(-1,10).mean(1)
            ax.plot(range(10,501,10),ys,color=color,lw=1.28,ls=style,label=model+' '+source)
        ax.set_xticks([0,100,200,300,400,500])
        ax.set_xlim(0,505)
        ax.set_yticks(yticks)
        ax.grid(axis='y')
        ax.set_title(title,fontsize=8.8,loc='left',color=INK,pad=6)
        if models[0]=='P2':
            ax.set_ylim(.0195,.0268)
        else:
            ax.set_ylim(.22,1.70)
        ax.legend(loc='upper right',ncol=2,handlelength=1.5,handletextpad=.5,
                  columnspacing=1.05,borderaxespad=.1,fontsize=7.4)
    finish(fig,'training')


def sensitivity(s):
    fig,ax=plt.subplots(figsize=(3.35,1.98))
    fig.subplots_adjust(left=.17,bottom=.255,right=.945,top=.85)
    v=s['validation']
    for i,line in enumerate(v['omit_one']):
        ax.plot([0,100],line,lw=.8,color='#B1C2CC',ls='--',label='各去掉一组布局' if i==0 else None)
    a,b=v['delta']
    q=100*v['crossing']
    ax.axhline(0,color=MUTED,lw=.8)
    ax.vlines(q,-16,0,color=TEAL,lw=.9,ls=':')
    ax.plot([0,100],[a,b],lw=1.75,color=BLUE,label='保留全部布局',zorder=4)
    ax.scatter([q],[0],s=18,zorder=5,facecolor='white',edgecolor=TEAL,lw=1.15)
    ax.annotate('77.3%',(q,0),xytext=(q-3,-6.4),ha='right',color=TEAL,fontsize=8.1)
    for x,y,dy in [(0,a,-14),(100,b,5)]:
        ax.plot(x,y,'o',color=BLUE,ms=3.8,zorder=5,clip_on=False)
        ax.annotate('%+.2f'%y,(x,y),xytext=(0,dy),textcoords='offset points',
                    ha='left' if x==0 else 'right',color=BLUE,fontsize=8.1)
    ax.set_ylim(-16,9.3)
    ax.set_xlim(0,100)
    ax.set_xticks([0,25,50,75,100],[f'{x}%' for x in [0,25,50,75,100]])
    ax.set_yticks([-15,-10,-5,0,5])
    ax.set_ylabel(r'$\Delta S$ (pp)',fontsize=7.8,labelpad=1.2)
    ax.grid(axis='y')
    ax.set_xlabel('教师抓稳后失败的验证权重 '+r'$q$',labelpad=2.8,fontsize=7.9)
    ax.legend(loc='lower left',bbox_to_anchor=(-.14,1.01),ncol=2,handlelength=1.5,
              columnspacing=1.3,handletextpad=.55,borderaxespad=0,fontsize=7.6)
    finish(fig,'validation')


def cubes():
    data=rows(B/'cube_case_traces.csv')
    fig,ax=plt.subplots(figsize=(3.35,1.9))
    fig.subplots_adjust(left=.17,bottom=.24,right=.96,top=.815)
    limit=float(data[0]['xy_limit_mm'])
    ax.axhspan(0,limit,facecolor='#ECF3F4')
    ax.axhline(limit,lw=.82,ls='--',color=MUTED)
    for num,label,col in [('0001','末步失败',ORANGE),('0022','末步成功',BLUE)]:
        d=[v for v in data if v['state_id'].endswith(num)]
        steps=[int(i['step']) for i in d]
        dist=[float(i['xy_mm']) for i in d]
        ax.plot(steps,dist,lw=1.34,label=label,c=col)
        ax.plot(steps[-1],dist[-1],'o',color=col,ms=3.3,clip_on=False)
    ax.annotate('第 34 步越界',(34,25.67),xytext=(49,111),ha='center',fontsize=7.2,color=ORANGE,
                arrowprops=dict(arrowstyle='->',color=ORANGE,lw=.7,connectionstyle="arc3,rad=-.10"))
    ax.set_ylim(0,190)
    ax.set_xlim(1,60)
    ax.set_yticks([0,50,100,150])
    ax.set_ylabel(r'$d_{xy}$ (mm)',fontsize=7.8,labelpad=1.2)
    ax.grid(axis='y')
    ax.set_xticks([1,10,20,30,40,50,60])
    ax.set_xlabel('控制步',labelpad=2.6,fontsize=7.9)
    ax.text(2,5.5,'容差内',fontsize=7.1,color=MUTED)
    ax.legend(loc='lower left',bbox_to_anchor=(-.09,1.025),ncol=2,handlelength=1.7,columnspacing=1.6,
              handletextpad=.5,borderaxespad=0,fontsize=7.6)
    finish(fig,'cube_offsets')


def cases():
    frames={}
    for case in load(A/'video_cases.json'):
        path=ROOT/case['video']
        cap=cv2.VideoCapture(str(path))
        images=[]
        while True:
            ok,f=cap.read()
            if not ok:break
            images.append(f)
        cap.release()
        last=case['steps']
        assert len(images)==last+1
        times=[0,last//3,last]
        # Narrow white gutters separate the same unaltered fields of view.
        gap=np.full((480,10,3),255,dtype=np.uint8)
        strip=np.concatenate([images[0],gap,images[times[1]],gap,images[last]],axis=1)
        assert cv2.imwrite(str(D/(path.stem+'.jpg')),strip,[cv2.IMWRITE_JPEG_QUALITY,94])
        frames[path.name]=times
    (A/'frame_indices.json').write_text(json.dumps(frames,indent=2)+'\n')


if __name__=='__main__':
    result=compute()
    gains(result)
    curves()
    sensitivity(result)
    cubes()
    cases()
