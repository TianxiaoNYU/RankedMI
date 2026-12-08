"""Rebuild the supplementary tables, and the values quoted in the main text, from the compact publication data."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'data/derived';OUT=ROOT/'results/tables'
NAMES={'centered':'Centered profile','profile':'Full profile','standardized':'Standardized profile','mean_sd':'Mean + SD',
       'mean':'Mean','sd':'SD','neighbor_agreement':'Adjusted neighbor agreement','entropy_deficit':'Mean entropy deficit',
       'ranked_abundance':'Ranked abundance','type_count':'Type count','geometry':'Geometry'}
ORDER=list(NAMES)[:8];LEVELS=['class','subclass','supertype','cluster']

def read(folder,name):return pd.read_csv(D/folder/(name+'.csv.gz'))

def concentration(values):
    """Mean over the top quarter of ranks minus the mean over the middle half (as in analysis.generalization)."""
    v=np.sort(np.asarray(values,float))[::-1];edges=np.arange(len(v)+1)/len(v)
    def segment(a,b):return float(np.sum(v*(np.clip(edges[1:],a,b)-np.clip(edges[:-1],a,b)))/(b-a))
    return segment(0,.25)-segment(.25,.75)

def spatch_counts():
    """Tumor-level and exact-section matches between RNA sections and adjacent CODEX sections (overlap regions)."""
    pairs=read('external','external_pair_distances');pairs=pairs[pairs['mode'].eq('common')&pairs.k.eq(10)]
    rna=[t+'_'+p for t in ['COAD','HCC','OV'] for p in ['Xenium_5K','CosMx_6K','Stereo-seq_v1_3']];codex=[r+'_CODEX' for r in rna]
    out={}
    for method,f in pairs.groupby('method'):
        lookup={frozenset([r.sample_a,r.sample_b]):r.distance for r in f.itertuples()}
        nearest=np.array([[lookup[frozenset([a,c])] for c in codex] for a in rna]).argmin(axis=1)
        out[method]=dict(exact=int(np.sum(nearest==np.arange(9))),tumor=int(np.sum(nearest//3==np.arange(9)//3)))
    return out

def cross_animal_tables():
    """Supplementary Table 5: the second mouse brain (Zhuang-ABCA-2)."""
    record=json.loads((D/'abca2/abca2_record.json').read_text())
    matching=read('abca2','abca2_matching_summary');matching['descriptor']=matching.method.map({**NAMES,'labelled_I':'Labelled Moran\'s I','labelled_composition':'Labelled class composition'})
    matching=matching.reindex(columns=['descriptor','method','median_abs_error_mm','within_0p5mm','spearman'])
    matching.to_csv(OUT/'S5a_cross_animal_matching.csv',index=False)
    seg=read('abca2','abca2_segmentation_sensitivity');seg.insert(0,'animal','ABCA-2')
    ref=read('axis','ap_segmentation_sensitivity').query('k==10 and min_cells==10');ref.insert(0,'animal','ABCA-1')
    seg=pd.concat([ref.drop(columns=['k','min_cells']),seg],ignore_index=True)
    seg.to_csv(OUT/'S5b_cross_animal_segmentation.csv',index=False)
    sections=read('axis','ap_regions');profiles=np.load(D/'axis/profiles.npz');second=read('abca2','abca2_sections')
    sections['concentration']=[concentration(profiles[s]) for s in sections.section]
    rows=[]
    for g in range(1,5):
        a=sections[sections.AP_region.eq(g)];b=second[second.AP_region.eq(g)]
        la=a.leading_population.value_counts();lb=b.leading_population.value_counts()
        rows.append(dict(group=g,abca1_sections=len(a),abca2_sections=len(b),
                         abca1_concentration_median=float(a.concentration.median()),abca2_concentration_median=float(b.concentration.median()),
                         abca1_leading_class=la.index[0],abca1_leading_sections=int(la.iloc[0]),
                         abca2_leading_class=lb.index[0],abca2_leading_sections=int(lb.iloc[0])))
    groups=pd.DataFrame(rows);groups.to_csv(OUT/'S5c_cross_animal_groups.csv',index=False)
    return record,matching,seg,groups

PERTURBATIONS={'subsample_0.75':'Cells kept, 75%','subsample_0.5':'Cells kept, 50%','subsample_0.25':'Cells kept, 25%',
               'noise_0.05':'Label noise, 5%','noise_0.1':'Label noise, 10%','noise_0.2':'Label noise, 20%',
               'radius':'Fixed-radius graph','geary':"Geary's C (ranked 1 - C)"}

def robustness_table():
    """Supplementary Table 6: class-level ABCA-1 profiles under perturbation, per replicate and summarized."""
    r=read('robustness','robustness_replicates')
    r.insert(0,'perturbation_label',r.perturbation.map(PERTURBATIONS))
    r.to_csv(OUT/'S6_robustness_replicates.csv',index=False)
    g=r.groupby('perturbation',sort=False)
    summary=pd.DataFrame(dict(replicates=g.size(),distance_spearman_full=g.distance_spearman_full.mean(),
        distance_spearman_full_min=g.distance_spearman_full.min(),distance_spearman_centered=g.distance_spearman_centered.mean(),
        concentration_pearson=g.concentration_pearson.mean(),concentration_pearson_min=g.concentration_pearson.min(),
        max_boundary_shift_mm=g.max_boundary_shift_mm.max(),same_group_min=g.same_region.min(),
        self_match_full=g.self_match_full.mean(),self_match_standardized=g.self_match_standardized.mean(),
        mean_ratio=g.mean_ratio.mean(),sd_ratio=g.sd_ratio.mean())).reindex(list(PERTURBATIONS))
    summary.insert(0,'perturbation_label',summary.index.map(PERTURBATIONS))
    summary.to_csv(OUT/'S6_robustness_summary.csv')
    return summary

TMA_MAIN=['2023_xenium_breast_tTMA1','2023_xenium_lung_tTMA1','2023_xenium_panhuman_tTMA1','2024_xenium_breast_tTMA1',
          '2023_cosmx_multitissue_tTMA1','2024_cosmx_multitissue_tTMA1']

def tma_tables():
    """Supplementary Table 7: tissue microarray sections and all comparisons behind Supplementary Fig. 6."""
    sections=pd.read_csv(D/'tma/sections.csv');label=sections.set_index('section').label
    sections.to_csv(OUT/'S7_tma_sections.csv',index=False)
    R=pd.read_csv(D/'tma/results.csv.gz')
    R.insert(R.columns.get_loc('section')+1,'section_label',R.section.map(label))
    R.insert(R.columns.get_loc('section_b')+1,'section_b_label',R.section_b.map(label))
    R.to_csv(OUT/'S7_tma_results.csv',index=False)
    return sections,R

def tma_values(sections,R):
    """Numbers quoted for the tissue microarrays in the main text."""
    cores=pd.read_csv(D/'tma/cores.csv.gz',dtype={'core':str});c20=cores[cores.depth.eq(20)]
    inc=sections[sections.included]
    v=dict(sections=int(len(inc)),cells=int(inc.kept.sum()),
           cores=int(len(c20)),median_core_cells=float(c20.cells.median()),median_K={str(d):float(cores[cores.depth.eq(d)].K.median()) for d in (12,20,30)})
    v['excluded']=sections[~sections.included].assign(x=lambda d:d.label+' '+d.array).x.tolist()
    tn=R[R.analysis.eq('tumor_normal')];six=tn[tn.section.isin(TMA_MAIN)]
    curves=pd.read_csv(D/'tma/tumor_normal_curves.csv.gz');halves={}
    for s,f in curves[curves.section.isin(TMA_MAIN)].groupby('section'):
        halves[s]=float(f[f['rank']<.5].difference.mean()/f[f['rank']>=.5].difference.mean())
    v['tumor_normal']=dict(patients=[int(six.groups.min()),int(six.groups.max())],max_P={str(d):float(f.P.max()) for d,f in six.groupby('depth')},
        positive_fraction=[float(six.positive.min()),float(six.positive.max())],median_difference=[float(six.effect.min()),float(six.effect.max())],
        upper_to_lower_half=[min(halves.values()),max(halves.values())],
        size_matched_significant={str(d):int((f.P_size_matched<.05).sum()) for d,f in six.groupby('depth')},
        size_matched_all_positive=bool((six.effect_size_matched>0).all()),
        centered_significant={str(d):int((f.P_centered<.05).sum()) for d,f in six.groupby('depth')},
        merscope_patients=tn[~tn.section.isin(TMA_MAIN)&tn.depth.eq(20)].set_index('section').groups.astype(int).to_dict())
    a=R[R.analysis.eq('patient_difference_agreement')]
    v['patient_difference_agreement']={f'{int(x)}-{int(y)}':dict(pairs=int(len(f)),median=float(f.effect.median()),min=float(f.effect.min()),
        max=float(f.effect.max()),positive=int((f.effect>0).sum())) for (x,y),f in a.groupby(['depth','depth_b'])}
    pi=R[R.analysis.eq('patient_identity')]
    v['patient_identity']={str(d):dict(significant=int((f.P<.05).sum()),sections=int(len(f))) for d,f in pi.groupby('depth')}
    pm=R[R.analysis.eq('patient_matching')&R.section.isin(TMA_MAIN)&R.section_b.isin(TMA_MAIN)]
    v['patient_matching']={f'{int(x)}-{int(y)}':dict(pairs=int(len(f)),median=float(f.effect.median()),chance=float(f.chance.median())) for (x,y),f in pm.groupby(['depth','depth_b'])}
    tw=R[R.analysis.eq('tissue_type')]
    v['tissue_type']={arr:dict(share=[float(f.effect.min()),float(f.effect.max())],chance=[float(f.chance.min()),float(f.chance.max())],
        max_P=float(f.P.max()),types=[int(f.groups.min()),int(f.groups.max())]) for arr,f in tw.groupby('array')}
    tm=R[R.analysis.eq('tissue_matching')];plat=sections.set_index('section').platform
    tm=tm.assign(cross=tm.section.map(plat)!=tm.section_b.map(plat))
    t2=tm[tm.array.eq('tTMA2')]
    v['ttma2_matching']=dict(types=int(t2.groups.iloc[0]),top1_20={k:float(f.effect.iloc[0]) for k,f in t2[t2.depth.eq(20)&t2.depth_b.eq(20)].groupby('descriptor')},
        mantel_profile=[float(t2[t2.descriptor.eq('profile')].mantel.min()),float(t2[t2.descriptor.eq('profile')].mantel.max())],
        mantel_P_max=float(t2[t2.descriptor.eq('profile')].P.max()))
    n20=tm[tm.array.eq('nTMA')&tm.depth.eq(20)&tm.depth_b.eq(20)&tm.descriptor.eq('profile')]
    v['ntma_matching']={k:dict(mantel=[float(f.mantel.min()),float(f.mantel.max())],P=[float(f.P.min()),float(f.P.max())]) for k,f in
        [('same_platform',n20[~n20.cross]),('cross_platform',n20[n20.cross])]}
    sc=R[R.analysis.eq('single_core')&R.descriptor.eq('profile')];sc=sc.assign(cross=sc.section.map(plat)!=sc.section_b.map(plat))
    v['single_core']={f'{arr}_{"cross" if c else "same"}':dict(exact=float(f.effect.median()),chance=float(f.chance.median())) for (arr,c),f in sc.groupby(['array','cross'])}
    return v

def text_values():
    """Values quoted in the main text that are not tabulated elsewhere."""
    sections=read('axis','ap_regions');full=np.load(D/'axis/full_distances.npy');std=np.load(D/'axis/standardized_distances.npy')
    i,j=np.triu_indices(len(sections),1)
    mean,sd=sections.mean_I.to_numpy(),sections.sd_I.to_numpy()
    moments=np.hypot(mean[i]-mean[j],sd[i]-sd[j])
    selection=json.loads((D/'maps/map_selection.json').read_text())
    matched=(np.abs(mean[i]-mean[j])<.005)&(np.abs(sd[i]-sd[j])<.005)
    region=sections.AP_region.to_numpy()
    curves=read('axis','ap_region_rank_curves');shape={}
    for g,f in curves.groupby('AP_region'):
        r=f.fractional_rank
        shape[f'G{g}']=dict(top_quarter_mean=float(f['median'][r<.25].mean()),middle_half_mean=float(f['median'][(r>=.25)&(r<.75)].mean()),
                            leading_median=float(f['median'].iloc[0]),sections=int((region==g).sum()))
    values=dict(section_pairs=int(len(i)),moment_matched_pairs=int(matched.sum()),
        moment_matched_cross_group=int((matched&(region[i]!=region[j])).sum()),
        moment_matched_selection=selection,
        spearman_standardized_vs_mean_sd=float(spearmanr(std[i,j],moments)[0]),
        spearman_full_vs_mean_sd=float(spearmanr(full[i,j],moments)[0]),
        median_full_W2=float(np.median(full[i,j])),regional_median_profiles=shape,
        brain_cells=int(sections.n_cells.sum()),class_K_range=[int(sections.K.min()),int(sections.K.max())])
    profiles=np.load(D/'axis/profiles.npz');conc=np.array([concentration(profiles[s]) for s in sections.section])
    values['concentration_median_by_group']={f'G{g}':float(np.median(conc[region==g])) for g in range(1,5)}
    record,matching,seg,groups=cross_animal_tables()
    values['abca2']=dict(record=record,matching=matching.set_index('method').to_dict(orient='index'))
    values['spatch_rna_codex']=spatch_counts()
    ext=read('external','external_benchmark');rr=ext[ext.task.eq('RNA_to_RNA')&ext['mode'].eq('full')&ext.k.eq(10)].set_index('method')
    values['spatch_rna_rna_tumor_correct_of_18']={m:int(round(rr.loc[m,'tissue_accuracy']*18)) for m in rr.index}
    types=read('external','external_types');types=types[types.k.eq(10)&types.eligible&types['mode'].eq('common')]
    summary=robustness_table();values['robustness']=summary.drop(columns='perturbation_label').to_dict(orient='index')
    values['robustness_record']=json.loads((D/'robustness/robustness_record.json').read_text())
    import sys;sys.path.insert(0,str(ROOT/'scripts'))
    from analysis.composition import composition_match
    match=composition_match(D);match.pop('fractions')
    values['composition_match']=match
    values['spatch_K_common']={kind:[int(x) for x in types.groupby(['sample']).size()[types.groupby('sample').kind.first().eq(kind)].agg(['min','max'])] for kind in ['transcriptome','proteome']}
    values['tma']=tma_values(*tma_tables())
    (OUT/'text_values.json').write_text(json.dumps(values,indent=2,default=str)+'\n')

def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    OUT=parser.parse_args().output
    OUT.mkdir(parents=True,exist_ok=True)
    survey=read('survey','six_dataset_samples').rename(columns={'cohort':'dataset','n':'retained_cells','K':'eligible_populations'})
    survey['analysis']='Six-dataset survey';survey['k']=10;survey['minimum_cells']=10
    survey['tissue']=survey.dataset.str.split('_').str[-1];survey['platform']=survey.dataset.str.split('_').str[0]
    sources={'Xenium_liver':('SCP3359','10.1016/j.cell.2025.11.031'),'MERFISH_brain':('ABCA_1','10.1038/s41586-023-06808-9'),
       'CosMx_bowel':('GSE234713','10.1038/s41467-023-40156-6'),'CODEX_lymphnode':('Provided by the authors','10.64898/2026.04.30.721705'),
       'MERFISH_lung':('SCP2510','10.1038/s41590-024-01792-2'),'Xenium_breast':('GSE243168','10.1038/s41467-023-43458-x')}
    survey['accession']=survey.dataset.map(lambda d:sources[d][0]);survey['source_url']=survey.dataset.map(lambda d:'https://doi.org/'+sources[d][1])
    ext=read('external','external_samples');ext=ext[ext.k.eq(10)&ext['mode'].eq('full')].copy()
    ext=ext.rename(columns={'n':'retained_cells','K':'eligible_populations'}).merge(read('external','external_qc'),on='sample',validate='one_to_one')
    ext['analysis']='SPATCH';ext['dataset']='SPATCH';ext['minimum_cells']=10;ext['accession']='SPATCH public processed files'
    ext['source_url']='https://doi.org/10.1038/s41467-025-64292-3';ext['platform']=ext.platform+ext.kind.map({'transcriptome':' RNA','proteome':' / CODEX'})
    axis=read('axis','sections').query('k==10 and min_cells==10').copy();axis['sample']=axis.section.str.replace('Zhuang-','',regex=False)
    ranks=read('brain','brain_ranks');cls=ranks[ranks.level.eq('class')].groupby('sample').I
    axis=axis.rename(columns={'n_cells':'retained_cells','n_raw':'source_n','min_cells':'minimum_cells'})
    axis['eligible_populations']=axis['sample'].map(cls.size());axis['mean_I']=axis['sample'].map(cls.mean());axis['sd_I']=axis['sample'].map(cls.std(ddof=0))
    axis['analysis']='ABCA-1 full series (class annotation)';axis['dataset']='MERFISH_brain';axis['tissue']='brain';axis['platform']='MERFISH'
    axis['accession']='ABCA_1';axis['source_url']='https://doi.org/10.1038/s41586-023-06808-9'
    columns=['analysis','dataset','sample','tissue','platform','retained_cells','eligible_populations','mean_I','sd_I','k','minimum_cells','source_n','retained_common','accession','source_url']
    second=read('abca2','abca2_sections').rename(columns={'section':'sample','n_cells':'retained_cells','K':'eligible_populations'})
    second['sample']=second['sample'].str.replace('Zhuang-','',regex=False)
    second['analysis']='ABCA-2 second animal (class annotation)';second['dataset']='MERFISH_brain_ABCA2';second['tissue']='brain';second['platform']='MERFISH'
    second['accession']='ABCA_2';second['source_url']='https://doi.org/10.1038/s41586-023-06808-9'
    second['k']=10;second['minimum_cells']=10
    inventory=pd.concat([survey,ext,axis,second],ignore_index=True).reindex(columns=columns)
    inventory.to_csv(OUT/'S1_sample_inventory.csv',index=False)

    # Complete comparison records are the compact published analysis record.
    brain=read('supporting','brain_comparisons')
    brain.to_csv(OUT/'S3_brain_comparisons.csv',index=False)
    public={k:v for k,v in NAMES.items() if k not in ['neighbor_agreement','entropy_deficit']}
    external=read('external','external_benchmark');external=external[external.method.isin(public)].copy();external['partition']='All source tumors'
    confirm=read('external','external_confirmation');confirm=confirm[confirm.method.isin(public)]
    comparisons=pd.concat([external,confirm],ignore_index=True);comparisons['descriptor']=comparisons.method.map(public)
    comparisons['queries']=comparisons.apply(lambda x:(18 if x.task=='RNA_to_RNA' else 9)*{'All source tumors':1,'discovery':2/3,'confirmation':1/3}[x.partition],axis=1).astype(int)
    comparisons['candidates']=comparisons.task.map({'RNA_to_RNA':3,'RNA_to_CODEX':9,'CODEX_to_RNA':9})
    comparisons['accuracy_target']=comparisons.task.map({'RNA_to_RNA':'Same tissue','RNA_to_CODEX':'Exact paired section','CODEX_to_RNA':'Exact paired section'})
    comparisons=comparisons.reindex(columns=['task','mode','k','partition','descriptor','method','queries','candidates','accuracy_target','accuracy','tissue_accuracy','pairwise_discrimination','reciprocal_midrank'])
    comparisons.to_csv(OUT/'S2_external_comparisons.csv',index=False)
    observed=read('brain','ordered_level_summary');observed=observed[observed.query_level.eq(observed.reference_level)]
    observed=100*observed.pivot(index='method',columns='query_level',values='accuracy')[LEVELS]
    randomized=100*read('brain','within_resolution_randomization_summary').pivot(index='method',columns='level',values='null_mean')[LEVELS]
    rows=[]
    for section,methods,frame in [('Observed',ORDER,observed),('Randomized labels (99 replicates)',['centered','standardized','neighbor_agreement','entropy_deficit'],randomized)]:
        for method in methods:rows.append(dict(section=section,descriptor=NAMES[method],method=method,**{l:frame.loc[method,l] for l in LEVELS}))
    final=pd.DataFrame(rows);final.to_csv(OUT/'S4_within_level_retrieval.csv',index=False)
    text_values()
    print('Generated Supplementary Tables 1-7 and text values.')

if __name__=='__main__':main()
