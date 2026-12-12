"""One explicit evidence-packet entry point for original medical numerical QA helpers."""
import argparse,json
from diagnostic_oracle import diagnostic
from ranking_oracle import audit_packet
from geometry_oracle import geometry
from segmentation_oracle import segmentation
from psnr_oracle import reconstruction
from split_oracle import memberships
from paired_oracle import paired
from multiplicity_oracle import multiplicity
from calibration_oracle import calibration
from survival_oracle import survival
from agreement_oracle import agreement
from decision_curve_oracle import decision_curve
from cohort_flow_oracle import cohort_flow
from effect_oracle import effects
from latency_oracle import latency
from noninferiority_oracle import compare_interval
from surface_distance_oracle import surface
from multiclass_oracle import multiclass
ORACLES=dict(diagnostic=diagnostic,ranking=audit_packet,geometry=geometry,segmentation=segmentation,psnr=reconstruction,split=memberships,paired=paired,multiplicity=multiplicity,calibration=calibration,survival=survival,agreement=agreement,decision_curve=decision_curve,flow=cohort_flow,effects=effects)
ORACLES.update(latency=latency,noninferiority=compare_interval,surface=surface,multiclass=multiclass)
from diagnostic_extensions import EXTENSIONS as DIAGNOSTIC_EXTENSIONS
ORACLES.update(DIAGNOSTIC_EXTENSIONS)
from inference_extensions import EXTENSIONS as INFERENCE_EXTENSIONS
ORACLES.update(INFERENCE_EXTENSIONS)
from study_extensions import EXTENSIONS as STUDY_EXTENSIONS
ORACLES.update(STUDY_EXTENSIONS)
from imaging_extensions import EXTENSIONS as IMAGING_EXTENSIONS
ORACLES.update(IMAGING_EXTENSIONS)
from evaluation_extensions import EXTENSIONS as EVALUATION_EXTENSIONS
ORACLES.update(EVALUATION_EXTENSIONS)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('oracle',choices=ORACLES);p.add_argument('packet');p.add_argument('output');a=p.parse_args()
    with open(a.packet,encoding='utf-8-sig') as f:r=ORACLES[a.oracle](json.load(f))
    with open(a.output,'x',encoding='utf-8') as f:json.dump(r,f,ensure_ascii=False,allow_nan=False,indent=2)
