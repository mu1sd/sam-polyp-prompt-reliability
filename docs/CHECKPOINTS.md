# Model Checkpoints

This repository does not redistribute SAM-family model weights.

Download checkpoints from the official project pages and set:

```bash
export SAM_VIT_B_CHECKPOINT=/path/to/sam_vit_b_01ec64.pth
export MOBILESAM_CHECKPOINT=/path/to/mobile_sam.pt
export MOBILESAM_REPO=/path/to/MobileSAM
export MEDSAM_VIT_B_CHECKPOINT=/path/to/medsam_vit_b.pth
export MEDSAM_REPO=/path/to/MedSAM
```

Primary analyses in the paper use MobileSAM and SAM-B. MedSAM is included only as an H1 supplementary baseline and is not used in OIS--failure association or selective rejection analyses.
