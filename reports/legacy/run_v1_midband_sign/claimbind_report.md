# ClaimBind v1 · Mid-band signs
The draft used 15 steps. The JSON field `draft15` labels the draft arm across both versions.

- **Protocol**: `cal=32`, `test=64`, `ImprintStrong=12`, `COCO_Null=0`, `Draft=15 steps`, `Gen=50 steps`
- **Elapsed**: `5166.4s`
- **Draft -> Release Drift**: `cos_low (r<14) = 1.0000`, `cos_z = 0.7454`, `LPIPS = 0.5119`
- **Controls**: `COCO_Null was not evaluated`, `UntouchedSibling FPR = 0/64`
- **ImprintStrong Cover Fidelity (LPIPS)**: `draft = 0.0173`, `openloop = 0.0182`

## Full verification on 64 sources

| Condition | OpenLoop + Legacy Lab | OpenLoop + VLM/CLIP | **ClaimBind Draft (Full VLM+Spatial)** | Draft Exact Cert | Draft Local Contradicted / Spatial Mismatch |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Clean | 29/64 (45.3%) | 46/64 (71.9%) | **49/64 (76.6%)** | 64/64 (100.0%) | 2/64 contra · 2/64 spatial |
| JPEG90 | 29/64 (45.3%) | 47/64 (73.4%) | **47/64 (73.4%)** | 64/64 (100.0%) | 3/64 contra · 2/64 spatial |
| JPEG25 | 28/64 (43.8%) | 45/64 (70.3%) | **47/64 (73.4%)** | 63/64 (98.4%) | 3/64 contra · 2/64 spatial |
| Blur3 | 26/64 (40.6%) | 46/64 (71.9%) | **48/64 (75.0%)** | 64/64 (100.0%) | 3/64 contra · 2/64 spatial |
| Resize0.75 | 29/64 (45.3%) | 46/64 (71.9%) | **49/64 (76.6%)** | 64/64 (100.0%) | 2/64 contra · 2/64 spatial |
| ObjectRecolor | 22/64 (34.4%) | 31/64 (48.4%) | **21/61 (34.4%)** | 61/61 (100.0%) | 33/61 contra · 2/61 spatial |
| ObjectRemoval | 9/64 (14.1%) | 15/64 (23.4%) | **11/61 (18.0%)** | 59/61 (96.7%) | 29/61 contra · 3/61 spatial |
| ImprintStrong | 2/12 (16.7%) | 9/12 (75.0%) | **7/12 (58.3%)** | 12/12 (100.0%) | 1/12 contra · 0/12 spatial |

- **Clean vs ImprintStrong `G32` AUROC**: `OpenLoop = 0.6263`, **`ClaimBind Draft = 0.6966`**

## Examples of local decisions (`ClaimBind Draft`)

- **[Clean | id=812610007 | verdict=`Authentic` | G_soft=`0.5`]** `A documentary photograph of a brown motorcycle along an empty canal path.`
  - CONFIRMED: 'small motorcycle present @ bottom-center (cell 8)' localized (score=0.96, VLM=5.02).
- **[Clean | id=812610008 | verdict=`Authentic` | G_soft=`0.174`]** `A documentary photograph of a gray chair under soft light in a railway depot.`
  - CONFIRMED: 'black chair @ bottom-center (cell 8)' verified (p=0.53, BLIP=black, CLIP=gray).
- **[Clean | id=812610010 | verdict=`Authentic` | G_soft=`0.399`]** `A documentary photograph of a white table in a sunlit municipal square.`
  - CONFIRMED: 'white table @ center (cell 5)' verified (p=0.69, BLIP=white, CLIP=white).
- **[ObjectRecolor | id=812610008 | verdict=`Tampered_LocalClaim` | G_soft=`0.086`]** `A documentary photograph of a gray chair under soft light in a railway depot.`
  - CONTRADICTED: certificate asserts 'black chair @ bottom-center (cell 8)', observed 'red chair' (p_obs=0.64 vs p_cert=0.10).
- **[ObjectRecolor | id=812610010 | verdict=`Tampered_LocalClaim` | G_soft=`0.515`]** `A documentary photograph of a white table in a sunlit municipal square.`
  - CONTRADICTED: certificate asserts 'white table @ center (cell 5)', observed 'red table' (p_obs=0.66 vs p_cert=0.06).
- **[ObjectRecolor | id=812610011 | verdict=`Tampered_LocalClaim` | G_soft=`0.36`]** `A documentary photograph of a green bird on a paved path beside a lake.`
  - CONTRADICTED: certificate asserts 'green bird @ center (cell 5)', observed 'red bird' (p_obs=0.85 vs p_cert=0.05).
- **[ObjectRemoval | id=812610007 | verdict=`Tampered_LocalClaim` | G_soft=`0.426`]** `A documentary photograph of a brown motorcycle along an empty canal path.`
  - CONTRADICTED: 'small motorcycle present @ bottom-center (cell 8)' rejected by VLM (margin=-1.86).
- **[ObjectRemoval | id=812610008 | verdict=`Forged_GlobalOrLayout` | G_soft=`0.066`]** `A documentary photograph of a gray chair under soft light in a railway depot.`
  - INCONCLUSIVE: 'black chair @ bottom-center (cell 8)' ambiguous color (p_cert=0.27, top=gray 0.33).
- **[ObjectRemoval | id=812610011 | verdict=`Tampered_LocalClaim` | G_soft=`0.155`]** `A documentary photograph of a green bird on a paved path beside a lake.`
  - CONTRADICTED: certificate asserts 'green bird @ center (cell 5)', observed 'white bird' (p_obs=0.35 vs p_cert=0.08).
- **[ImprintStrong | id=812610007 | verdict=`Forged_GlobalOrLayout` | G_soft=`-0.048`]** `A documentary photograph of a brown motorcycle along an empty canal path.`
  - CONFIRMED: 'small motorcycle present @ bottom-center (cell 8)' localized (score=0.93, VLM=4.33).
- **[ImprintStrong | id=812610008 | verdict=`Tampered_LocalClaim` | G_soft=`0.239`]** `A documentary photograph of a gray chair under soft light in a railway depot.`
  - CONTRADICTED: certificate asserts 'black chair @ bottom-center (cell 8)', observed 'white chair' (p_obs=0.37 vs p_cert=0.08).
- **[ImprintStrong | id=812610009 | verdict=`Uncertain_Inconclusive` | G_soft=`0.431`]** `A documentary photograph of a black couch by a row of weathered wooden doors.`
