"""Render vector charts and editable cas-sc fragments from reconciled tables."""
import csv
import math
import numpy as np
from .inference import check

INK='#17334B'
BLUE='#146C9A'
GOLD='#A84C10'
TEAL='#007765'
GREY='#546878'
SC=('S1','S2','S3','S4')
MOD=('M1','M2','M3','M4')
PH=('train','validation','test')
BASE=dict(split='F',setting='B')
MAIN=dict(**BASE,dispersion='one',policy='I2',phase='test')
LABEL='MANUFACTURED   /   DRY RUN ONLY'


def fmt(v,nd=3):
    return f'{float(v):.{nd}f}' if v is not None and math.isfinite(v) else 'NA'


def matches(r,kw):
    return all(r[k]==v for k,v in kw.items())


def only(rows,**kw):
    found=[r for r in rows if matches(r,kw)]
    check(len(found)==1,'chart record count')
    return found[0]


def interval(ax,x,y,lo,hi,color=BLUE,marker='o',vert=False,lw=1.5):
    if not math.isfinite(x):
        ax.text(.5,y,'NA',color=GREY,ha='center',va='center',transform=ax.get_yaxis_transform())
        return
    if vert:
        ax.plot([y,y],[lo,hi],color=color,lw=lw)
        ax.plot(y,x,marker,color=color,ms=4)
    else:
        ax.plot([lo,hi],[y,y],color=color,lw=lw)
        ax.plot(x,y,marker,color=color,ms=4)


def tab(caption,label,heads,body,notes):
    """booktabs is already loaded by the original v3 single-column source."""
    rows=['\\begin{table}[htbp]','\\centering\\small',
          '\\caption{Dry run. '+caption+'}\\label{tab:dry-'+label+'}',
          '\\begin{tabular}{@{}l'+'r'*(len(heads)-1)+'@{}}','\\toprule',
          ' & '.join(heads)+' '+chr(92)*2,'\\midrule']
    for values in body:
        check(len(values)==len(heads),'TeX table width')
        rows.append(' & '.join(map(str,values))+' '+chr(92)*2)
    rows+=['\\bottomrule','\\end{tabular}\\par','\\medskip',
           '\\parbox{0.95\\linewidth}{\\footnotesize '+notes+' Manufactured values only.}',
           '\\end{table}','']
    return '\n'.join(rows)


def render(path,tables,domain='DEV'):
    global LABEL
    production=domain=='STUDY'
    LABEL='SYNTHETIC FLEETS   /   RIE27-P1' if production else 'MANUFACTURED   /   DRY RUN ONLY' 
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plotdir=path/'figures'
    plotdir.mkdir()
    titles=[]
    sources=[]
    tex=[]
    tabs=[]
    with plt.rc_context({'pdf.fonttype':42,'font.size':8,'axes.titlesize':9,
                         'axes.labelsize':8,'font.family':'DejaVu Sans',
                         'xtick.labelsize':7.5,'ytick.labelsize':7.5,
                         'axes.spines.right':False,'axes.spines.top':False,
                         'axes.edgecolor':'#9EACB5','axes.labelcolor':INK,
                         'xtick.color':INK,'ytick.color':INK,'text.color':INK}):
        def save(fig,tag,title,caption):
            num=tag[1:]
            filename=f'figure_{num}.pdf' if production else f'figure_{num}_dry.pdf'
            fig.text(.02,.982,title,ha='left',va='top',size=10.5,color=INK,weight='bold')
            fig.text(.02,.018,LABEL,ha='left',va='bottom',size=6.5,color=GOLD,weight='bold')
            fig.savefig(plotdir/filename,metadata={'CreationDate':None,'ModDate':None,
                'Title':title+' | '+LABEL})
            plt.close(fig)
            titles.append((tag,filename,caption))
            tex.extend(['\\begin{figure}[htbp]','\\centering',
                        '\\includegraphics[width=0.95\\textwidth]{figures/'+filename+'}',
                        '\\caption{Dry run. '+caption.replace('%','\\%')+' Manufactured values only.}',
                        '\\label{fig:dry-'+tag+'}','\\end{figure}',''])
        def take(tag,name,**kw):
            rows=[]
            for i,r in enumerate(tables[name],1):
                if matches(r,kw):
                    sources.append((tag,name,i))
                    rows.append(r)
            check(rows,'empty chart source')
            return rows
        fig,ax=plt.subplots(figsize=(6.6,2.8))
        fig.subplots_adjust(left=.255,right=.96,top=.78,bottom=.25)
        rows=take('F1','primary')
        ax.axvline(0,color=GREY,lw=.8,ls='--')
        body=[]
        for j,r in enumerate(rows):
            x=r['difference_h']
            c=BLUE if j<2 else GOLD
            ax.plot([r['lower98_75_h'],r['upper98_75_h']],[j,j],color=c,lw=1)
            interval(ax,x,j,r['lower95_h'],r['upper95_h'],c,lw=3.5)
            ax.plot(x,j,'o',color=c,ms=5,mec='white',mew=.8)
            body.append([r['scenario']+' '+r['comparison'],r['n_contributing'],fmt(x),
                         fmt(r['mcse_h']),'['+fmt(r['lower95_h'])+', '+fmt(r['upper95_h'])+']',
                         '['+fmt(r['lower98_75_h'])+', '+fmt(r['upper98_75_h'])+']'])
        ax.set_yticks(range(4),[r['scenario']+'   '+r['comparison'].replace(' minus ',' − ') for r in rows])
        ax.invert_yaxis()
        ax.margins(y=.18)
        ax.set_xlabel('CRPS difference (labour h)     ·     negative favours first model')
        fig.text(.02,.83,'Thick lines show 95% intervals. Thin extensions show 98.75% intervals.',color=GREY)
        save(fig,'F1','Test error under the planning policy',
             'Paired differences in mean CRPS in labour hours for months 61 to 72. Negative values favour the first model. Thick and thin intervals show 95% and 98.75% confidence respectively.')
        tabs.append(tab('Paired CRPS differences in labour hours.','primary',
            ['Comparison','$n$','Mean','MCSE','95\\% interval','98.75\\% interval'],body,
            'Each family contributes once. A negative value favours the first model.'))
        def desc(tag,s,level,var,**kw):
            return take(tag,'descriptives',scenario=s,level=level,variable=var,**BASE,**kw)
        p=desc('F2','S2','element','prevalence',mask='C4')
        counts=desc('F2','S2','element','count',mask='C4')
        fig,ax=plt.subplots(figsize=(6.6,3.35))
        fig.subplots_adjust(left=.13,right=.96,top=.78,bottom=.26)
        body=[]
        for j,ph in enumerate(PH):
            r=only(p,phase=ph)
            q=only(counts,phase=ph)
            c=GOLD if j==2 else BLUE
            interval(ax,r['estimate'],j,r['lo95'],r['hi95'],c,vert=True,lw=2)
            body.append([ph.capitalize(),q['n_planned'],q['n_empty'],q['n_rows'],fmt(q['estimate'],1),
                         fmt(r['estimate'])])
        ax.set_ylim(bottom=0)
        ax.set_xlim(-.5,2.5)
        ax.grid(axis='y',color='#E0E7EC',lw=.55)
        ax.set_ylabel('C4 fraction')
        ax.set_xticks(range(3),[p.capitalize()+'\n'+str(only(counts,phase=p)['n_rows'])+' rows'
                              for p in PH])
        fig.text(.02,.835,'Within-family fractions and 95% intervals. Labels count all C4 rows.',color=GREY)
        save(fig,'F2','S2 prevalence before and after month 60',
             'C4 fraction by phase with 95% whole-family intervals. Families without C4 records contribute zero to prevalence.')
        tabs.append(tab('S2 C4 support by phase.','support',
            ['Phase','Families','Empty','C4 rows','Mean count','Fraction'],body,
            'Counts include empty families. Conditional losses are undefined for those families.'))
        rows=take('F3','intervals',**MAIN,scenario='S2')
        fig,axs=plt.subplots(1,3,figsize=(6.6,3.6))
        fig.subplots_adjust(left=.09,right=.96,bottom=.23,top=.75,wspace=.35)
        body=[]
        for ax,(x,y,title) in zip(axs,[('coverage','cov','Coverage (fraction)'),
                        ('width_h','width','Width (labour h)'),('interval_score_h','score','Score (labour h)')]):
            ax.set_title(title)
            if y=='cov':
                ax.axvline(.8,ls='--',lw=.85,color=GREY)
            for j,m in enumerate(MOD):
                for offset,mask,c,shape in [(-.14,'ALL',BLUE,'o'),(.14,'C4',GOLD,'D')]:
                    r=only(rows,model=m,mask=mask)
                    interval(ax,r[x],j+offset,r['lo95_'+y],r['hi95_'+y],c,shape)
                    if y=='cov':
                        body.append([m,mask,r['n_families'],r['n_sparse'],fmt(r['coverage']),
                                     fmt(r['width_h'],2),fmt(r['interval_score_h'],2)])
            ax.set_yticks(range(4),MOD if y=='cov' else ['']*4)
            ax.set_ylim(3.5,-.5)
            ax.tick_params(axis='x',labelrotation=20)
        fig.text(.09,.855,'●   All rows',color=BLUE)
        fig.text(.27,.855,'◆   C4 rows',color=GOLD)
        fig.text(.45,.855,'Dashed line marks 80% nominal coverage.',color=GREY)
        save(fig,'F3','S2 test intervals by planning model',
             'Central 80% interval coverage, width and interval score for all rows and C4 rows. Horizontal bars give 95% intervals. Families with 1 to 9 C4 rows remain included.')
        tabs.append(tab('S2 test intervals under the planning policy.','intervals',
                   ['Model','Mask','Families','Sparse','Coverage','Width (h)','Score (h)'],body,
                   'Sparse means one to nine rows. The coverage target is 0.80. NA indicates no observations.'))
        rows=take('F4','effects',scale='absolute')
        fig,axs=plt.subplots(1,2,figsize=(6.6,3.7))
        fig.subplots_adjust(left=.225,right=.93,top=.75,bottom=.23,wspace=.35)
        for j,ax in enumerate(axs):
            ax.axvline(0,color=GREY,ls='--',lw=.8)
            pair=('M2_M1','M3_M2')[j]
            ax.set_title(pair.replace('_',' − '))
            for i,variant in enumerate('NWCL'):
                for s,dy,c,m in [('S1',-.14,BLUE,'o'),('S2',.14,GOLD,'D')]:
                    r=only(rows,contrast=f'{s}_change_{variant}_F_I2_one_{pair}')
                    interval(ax,r['estimate'],i+dy,r['lo95'],r['hi95'],c,m)
                    ax.text(1.025,i+dy,str(r['n_families']),color=c,va='center',
                            transform=ax.get_yaxis_transform(),size=6.4)
            ax.set_yticks(range(4),['No direct effect','Quarter effect','Count noise','Severity noise']
                          if j==0 else ['']*4)
            ax.set_ylim(3.5,-.5)
            ax.set_xlabel('Gap change (labour h)')
        fig.text(.02,.855,'●  S1',color=BLUE)
        fig.text(.15,.855,'◆  S2',color=GOLD)
        fig.text(.28,.855,'Variant minus matched base. Counts at right show eligible families.',color=GREY)
        save(fig,'F4','Change in signed CRPS gaps',
             'Each variant is compared to the same first 40 base families. Negative values mean a more negative signed gap. Bars give 95% intervals.')
        def panels(tag,common):
            rr=take(tag,'bins',**MAIN,mask='ALL',threshold='T0',diagnostic='reliability',
                    cohort='common_models' if common else 'unconditional')
            fig,axes=plt.subplots(4,4,figsize=(7.2,8.6),sharex=True,sharey=True)
            fig.subplots_adjust(left=.102,right=.98,top=.87,bottom=.115,hspace=.44,wspace=.22)
            methods=[('raw',BLUE,'o')]+([('train_iso',GOLD,'^'),('val_iso',TEAL,'s')] if common else [])
            for row,s in enumerate(SC):
                for col,model in enumerate(MOD):
                    ax=axes[row,col]
                    ax.plot([0,1],[0,1],ls='--',color='#99A9B4',lw=.7)
                    ax.set(xlim=(-.03,1.03),ylim=(-.03,1.03),xticks=[0,.5,1],yticks=[0,.5,1])
                    ax.tick_params(labelsize=6)
                    if not row:
                        ax.set_title(model)
                    if not col:
                        ax.set_ylabel(s)
                    for mi,(method,c,mk) in enumerate(methods):
                        vals=[only(rr,scenario=s,model=model,method=method,bin=k) for k in range(1,6)]
                        x=[r['mean_p'] for r in vals]
                        y=[r['observed_rate'] for r in vals]
                        ax.plot(x,y,lw=.9,color=c,marker=mk,ms=2.7)
                        for r in vals:
                            if r['n_rows']:
                                ax.plot([r['lo95_p'],r['hi95_p']],[r['observed_rate']]*2,color=c,lw=.6)
                                ax.plot([r['mean_p']]*2,[r['lo95_observed'],r['hi95_observed']],color=c,lw=.6)
                        ax.text(.5,(-.232 if row==3 else -.14)-mi*.083,'  '.join(str(r['n_rows']) for r in vals),
                            transform=ax.transAxes,ha='center',size=5.4,color=c)
            fig.text(.1,.925,'●  Raw',color=BLUE)
            if common:
                fig.text(.3,.925,'▲  Training map',color=GOLD)
                fig.text(.59,.925,'■  Validation map',color=TEAL)
            fig.text(.015,.5,'Observed event rate',rotation=90,va='center',color=GREY)
            fig.text(.5,.045,'Mean probability of strict exceedance',ha='center')
            save(fig,tag,'T0 reliability on '+('common eligible families' if common else 'all test families'),
                'Reliability by model and scenario for '+('families with both maps for all four models' if common else 'all families')+
                '. Counts below panels give the five ascending bin sizes in legend order. Zero denotes an empty bin and breaks the curve. Bars show 95% family intervals.')
        panels('F5',True)
        panels('F5b',False)
        fig,ax=plt.subplots(figsize=(6.6,3.3))
        fig.subplots_adjust(left=.12,right=.95,top=.76,bottom=.25)
        body=[]
        for i,s in enumerate(SC):
            a=only(desc('F6',s,'cluster','I2_recovery_ari',phase='test',mask='ALL'))
            b=only(desc('F6',s,'stability','I2_stability_ari_mean',phase='train',mask='ALL'))
            if s=='S4':
                check(math.isnan(a['estimate']) and a['reason']=='no discrete truth','S4 plot')
                ax.text(.02,i-.125,'NA   No discrete truth',va='center',color=GREY,
                        transform=ax.get_yaxis_transform(),size=7)
            else:
                interval(ax,a['estimate'],i-.125,a['lo95'],a['hi95'],BLUE)
            interval(ax,b['estimate'],i+.125,b['lo95'],b['hi95'],GOLD,'D')
            body.append([s,a['n_families'],fmt(a['estimate']),b['n_families'],fmt(b['estimate'])])
        ax.set_ylim(3.5,-.5)
        ax.set_yticks(range(4),SC)
        ax.set_xlabel('Adjusted Rand index')
        fig.text(.12,.84,'●  Recovery on test rows',color=BLUE)
        fig.text(.5,.84,'◆  Stability under block deletion',color=GOLD)
        save(fig,'F6','Partition recovery and stability under I2',
             'Recovery compares assigned and true states. S4 recovery is NA because there is no discrete truth. Stability averages 12 deletion agreements per family. Bars give 95% intervals.')
        tabs.append(tab('Partition agreement under I2.','structure',
                  ['Scenario','Families','Test recovery','Families','Stability'],body,
                  'S4 recovery is NA because there is no discrete truth. Stability remains defined.'))
        rr=take('F7','bins',**MAIN,mask='ALL',threshold='T0',diagnostic='PIT',
                cohort='unconditional',method='raw')
        fig,axes=plt.subplots(4,4,figsize=(7.2,6.7),sharex=True,sharey=True)
        fig.subplots_adjust(left=.1,right=.98,bottom=.115,top=.855,hspace=.23,wspace=.18)
        for row,s in enumerate(SC):
            for col,model in enumerate(MOD):
                ax=axes[row,col]
                if not row:
                    ax.set_title(model)
                if not col:
                    ax.set_ylabel(s)
                ax.axhline(.1,color=GOLD,ls='--',lw=.85)
                for j in range(1,11):
                    r=only(rr,scenario=s,model=model,bin=j)
                    ax.bar(j,r['observed_rate'],color=BLUE,width=.75)
                    ax.plot([j,j],[r['lo95_observed'],r['hi95_observed']],lw=.7,color=INK)
                ax.set_xticks([1,5,10])
                ax.tick_params(labelsize=6)
                ax.set_ylim(bottom=0)
        fig.text(.5,.045,'PIT bin (ascending deciles)',ha='center')
        fig.text(.01,.5,'Fraction of test rows',va='center',rotation=90)
        fig.text(.02,.922,'Vertical bars give 95% intervals. Dashed lines mark 0.10.',color=GREY)
        save(fig,'F7','Randomised probability integral transform under I2',
             'Raw test PIT in ten fixed bins with 95% family intervals. The dashed line marks equal mass in each bin.')
    (path/'tables.tex').write_text('\n'.join(tabs),encoding='utf8')
    (path/'figures.tex').write_text('\n'.join(tex),encoding='utf8')
    (path/'dry.tex').write_text(r'''\documentclass[10pt]{article}
\usepackage{graphicx,booktabs}
\usepackage[margin=24mm]{geometry}
\begin{document}
\section*{Manufactured report for layout checks}
No study forecasts or pilot outcomes appear in this document.
\input{tables}
\clearpage
\input{figures}
\end{document}
''',encoding='utf8')
    for name,header,rows in [('captions',['id','file','caption'],titles),
                              ('chart_rows',['id','table','row_after_header'],sources)]:
        with (path/f'{name}.csv').open('w',encoding='utf8',newline='') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(header)
            w.writerows(rows)
    (path/'README.txt').write_text('Manufactured grid for dry reporting only. No substantive conclusions.\n'
        'All bootstrap indices use the indicated disposable role-9 streams.\n'
        'Each chart_rows line identifies a source record in the named CSV after the header.\n'
        'PIT observed_rate gives a fraction of all masked rows. Reliability rates use bin counts.\n'
        'S4 recovery is NA throughout because no discrete truth exists.\n'
        'Tables and figures are editable LaTeX fragments for the single-column v3 format.\n'
        'The dry.tex wrapper can be compiled with pdfLaTeX and the listed packages.\n',encoding='utf8')

    if production:
        for name in ('figures.tex','tables.tex'):
            file=path/name
            txt=file.read_text().replace('Dry run. ','').replace(' Manufactured values only.','')
            file.write_text(txt.replace(':dry-',':study-'),encoding='utf8')
        wrapper=path/'dry.tex'
        txt=wrapper.read_text().replace('Manufactured report for layout checks','Paired forecasts for synthetic fleets')
        txt=txt.replace('No study forecasts or pilot outcomes appear in this document.',
                        'Validation and test periods are reported separately. Results await independent review.')
        (path/'report.tex').write_text(txt,encoding='utf8')
        wrapper.unlink()  # only this new, uncommitted staging file
        (path/'README.txt').write_text('RIE27-P1-v1. Synthetic STUDY summaries for independent verification.\n'
            'Forecast losses are paired by family. Primary rows use only test months 61 to 72.\n'
            'S4 recovery is unavailable by design. See reasons and denominators for all comparisons.\n'
            'The chart_rows file indexes data rows after each CSV header.\n',encoding='utf8')
