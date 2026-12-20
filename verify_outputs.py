"""Verify metrics and paired correctness tests from the archived prediction records.
Usage: python verify_outputs.py /path/to/paper_outputs
This does not rerun model training or check clinical independence.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

ap=argparse.ArgumentParser()
ap.add_argument('outputs',type=Path)
r=ap.parse_args().outputs
p=pd.read_csv(r/'border_robustness/border_robustness_predictions.csv')
metrics=pd.read_csv(r/'border_robustness/border_robustness_metrics.csv')
con=pd.read_csv(r/'tables/consolidated_bidirectional_results.csv')
counts=pd.read_csv(r/'tables/external_confusion_matrix_counts.csv')
assert len(p)==31575
ng=0
for k,g in p.groupby(['direction','model','condition']):
    assert len(g)==g.relative_path.nunique()
    ref=metrics[(metrics.direction==k[0])&(metrics.model==k[1])&(metrics.condition==k[2])].iloc[0]
    a=accuracy_score(g.true_label,g.predicted_label)
    b=balanced_accuracy_score(g.true_label,g.predicted_label)
    f=f1_score(g.true_label,g.predicted_label,average='macro')
    assert len(g)==ref.n_images and np.allclose([a,b,f],[ref.accuracy,ref.balanced_accuracy,ref.macro_f1],rtol=0,atol=1e-12)
    if k[2]=='original':
        record=con[(con.direction==k[0])&(con.model==k[1])].iloc[0]
        assert len(g)==record.test_images and np.allclose([a,b,f],[record.accuracy,record.balanced_accuracy,record.macro_f1],rtol=0,atol=1e-12)
    ng+=1
assert ng==30
print(f'PASS: {len(p):,} prediction rows, {ng} metric groups.')
p=p[p.condition=='original'].copy()
assert len(counts)==160
for row in counts.itertuples():
    g=p[(p.direction==row.direction)&(p.model==row.model)]
    assert ((g.true_label==row.true_class)&(g.predicted_label==row.predicted_class)).sum()==row.count
print(f'PASS: {len(counts)} confusion matrix cells.')
for fn,d in [('copy_figshare_paired_model_comparisons.csv','UCI_to_Figshare'),('copy_uci_paired_model_comparisons.csv','Figshare_to_UCI')]:
    t=pd.read_csv(r/'tables'/fn); g=p[p.direction==d].copy();g['is_correct']=g.true_label==g.predicted_label
    w=g.pivot(index='relative_path',columns='model',values='is_correct')
    raw=[]
    for row in t.itertuples():
        a,b=w[row.model_a],w[row.model_b]
        aw,bw=int((a&~b).sum()),int((~a&b).sum())
        assert aw==row.mcnemar_a_correct_b_wrong and bw==row.mcnemar_a_wrong_b_correct
        pv=binomtest(aw,aw+bw,.5).pvalue if aw+bw else 1.
        assert np.isclose(pv,row.mcnemar_exact_p,rtol=1e-10,atol=1e-14)
        raw.append(pv)
    order=np.argsort(raw)
    adjusted=np.empty(len(raw))
    adjusted[order]=np.minimum(1,np.maximum.accumulate(np.array(raw)[order]*(len(raw)-np.arange(len(raw)))))
    assert np.allclose(adjusted,t.mcnemar_holm_adjusted_p,rtol=1e-10,atol=1e-14)
    print(f'PASS: {d}, {len(t)} paired raw and Holm-adjusted McNemar p values.')
a=pd.read_csv(r/'figures_final/matched_gradcam_prediction_audit.csv')
assert len(a)==18 and (a.saved_prediction==a.reconstructed_prediction).all() and a.prediction_matches.all()
print('PASS: all 18 matched Grad-CAM reconstructed labels.')
print('These are internal consistency checks. Original acquisition independence and model retraining are not established.')

# The deposited manifests are a sibling of paper_outputs.
man=r.parent/'manifests_and_audits'
if man.is_dir():
    import hashlib
    inventory=pd.read_csv(r/'final_freeze/artifact_inventory_sha256.csv').set_index('relative_path')
    paths=[x for x in man.iterdir() if x.is_file()]
    assert len(paths)==20
    for x in paths:
        assert hashlib.sha256(x.read_bytes()).hexdigest()==inventory.loc[x.name,'sha256']
    print(f'PASS: {len(paths)} supplied manifests and audits match the original SHA-256 inventory.')
    for tr,va in [('uci_train_grouped_le4.csv','uci_validation_grouped_le4.csv'),('figshare_reverse_train_manifest.csv','figshare_reverse_validation_manifest.csv')]:
        train=pd.read_csv(man/tr); val=pd.read_csv(man/va)
        assert set(train.relative_path).isdisjoint(val.relative_path)
        assert set(train.group_id).isdisjoint(val.group_id)
        print(f'PASS: {tr} and {va}: no shared image paths or group IDs.')
    for d,fn in [('UCI_to_Figshare','figshare_external_test_manifest.csv'),('Figshare_to_UCI','uci_reverse_test_provisional_manifest_le8.csv')]:
        label=pd.read_csv(man/fn).set_index('relative_path').research_label.sort_index()
        pred=p[p.direction==d][['relative_path','true_label']].drop_duplicates().set_index('relative_path').true_label.sort_index()
        assert label.equals(pred)
        print(f'PASS: {d}, all {len(label):,} screened external test paths and labels match the predictions.')
else:
    print('SKIP: manifest directory not present.')
print('NOTE: original full per-class probability files are unavailable; recorded AUROC is not independently recomputed.')
