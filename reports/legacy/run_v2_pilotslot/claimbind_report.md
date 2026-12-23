# ClaimBind v2 · Pilot-coupled magnitude slots
The draft used 25 steps. The JSON field `draft15` labels the draft arm across both versions.

- **Protocol**: `cal=32`, `test=64`, `ImprintStrong=12`, `COCO_Null=64`, `Draft=25 steps`, `Gen=50 steps`
- **Elapsed**: `4896.9s`
- **Draft -> Release Drift**: `cos_low (r<14) = 1.0000`, `cos_z = 0.9346`, `LPIPS = 0.3572`
- **Controls**: `COCO_Null FPR = 0/64`, `UntouchedSibling FPR = 0/64`
- **ImprintStrong Cover Fidelity (LPIPS)**: `draft = 0.0185`, `openloop = 0.0178`

## Full verification on 64 sources

| Condition | OpenLoop + Legacy Lab | OpenLoop + VLM/CLIP | **ClaimBind Draft (Full VLM+Spatial)** | Draft Exact Cert | Draft Local Contradicted / Spatial Mismatch |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Clean | 29/64 (45.3%) | 43/64 (67.2%) | **55/64 (85.9%)** | 64/64 (100.0%) | 2/64 contra · 0/64 spatial |
| JPEG90 | 29/64 (45.3%) | 45/64 (70.3%) | **56/64 (87.5%)** | 64/64 (100.0%) | 1/64 contra · 0/64 spatial |
| JPEG25 | 29/64 (45.3%) | 42/64 (65.6%) | **48/64 (75.0%)** | 61/64 (95.3%) | 1/64 contra · 0/64 spatial |
| Blur3 | 28/64 (43.8%) | 44/64 (68.8%) | **54/64 (84.4%)** | 64/64 (100.0%) | 1/64 contra · 0/64 spatial |
| Resize0.75 | 29/64 (45.3%) | 45/64 (70.3%) | **55/64 (85.9%)** | 64/64 (100.0%) | 2/64 contra · 1/64 spatial |
| ObjectRecolor | 20/64 (31.2%) | 27/64 (42.2%) | **19/59 (32.2%)** | 59/59 (100.0%) | 36/59 contra · 0/59 spatial |
| ObjectRemoval | 9/64 (14.1%) | 12/64 (18.8%) | **13/59 (22.0%)** | 55/59 (93.2%) | 22/59 contra · 5/59 spatial |
| ImprintStrong | 2/12 (16.7%) | 8/12 (66.7%) | **5/12 (41.7%)** | 12/12 (100.0%) | 0/12 contra · 1/12 spatial |

- **Clean vs ImprintStrong `G32` AUROC**: `OpenLoop = 0.6185`, **`ClaimBind Draft = 0.8711`**

## Examples of local decisions (`ClaimBind Draft`)

- **[Clean | id=812610007 | verdict=`Authentic` | G_soft=`0.389`]** `A documentary photograph of a brown motorcycle along an empty canal path.`
  - CONFIRMED: 'brown motorcycle @ lower-mid-center-right (grid 2,2)' verified (p=0.60, BLIP=brown, CLIP=brown).
- **[Clean | id=812610010 | verdict=`Authentic` | G_soft=`0.325`]** `A documentary photograph of a white table in a sunlit municipal square.`
  - CONFIRMED: 'white table @ bottom-center-right (grid 3,2)' verified (p=0.73, BLIP=white, CLIP=white).
- **[Clean | id=812610011 | verdict=`Authentic` | G_soft=`0.273`]** `A documentary photograph of a green bird on a paved path beside a lake.`
  - CONFIRMED: 'green bird @ lower-mid-center-right (grid 2,2)' verified (p=0.90, BLIP=green, CLIP=green).
- **[ObjectRecolor | id=812610007 | verdict=`Tampered_LocalClaim` | G_soft=`0.034`]** `A documentary photograph of a brown motorcycle along an empty canal path.`
  - CONTRADICTED: certificate asserts 'brown motorcycle @ lower-mid-center-right (grid 2,2)', observed 'blue motorcycle' (p_obs=0.74 vs p_cert=0.03).
- **[ObjectRecolor | id=812610010 | verdict=`Tampered_LocalClaim` | G_soft=`0.336`]** `A documentary photograph of a white table in a sunlit municipal square.`
  - CONTRADICTED: certificate asserts 'white table @ bottom-center-right (grid 3,2)', observed 'red table' (p_obs=0.66 vs p_cert=0.12).
- **[ObjectRecolor | id=812610011 | verdict=`Tampered_LocalClaim` | G_soft=`0.159`]** `A documentary photograph of a green bird on a paved path beside a lake.`
  - CONTRADICTED: certificate asserts 'green bird @ lower-mid-center-right (grid 2,2)', observed 'red bird' (p_obs=0.75 vs p_cert=0.10).
- **[ObjectRemoval | id=812610010 | verdict=`Forged_GlobalOrLayout` | G_soft=`0.243`]** `A documentary photograph of a white table in a sunlit municipal square.`
  - INCONCLUSIVE: 'white table @ bottom-center-right (grid 3,2)' ambiguous color (p_cert=0.15, top=black 0.26).
- **[ObjectRemoval | id=812610011 | verdict=`Forged_GlobalOrLayout` | G_soft=`-0.006`]** `A documentary photograph of a green bird on a paved path beside a lake.`
  - INCONCLUSIVE: 'green bird @ lower-mid-center-right (grid 2,2)' ambiguous color (p_cert=0.10, top=gray 0.20).
- **[ObjectRemoval | id=812610016 | verdict=`Tampered_LocalClaim` | G_soft=`0.181`]** `A documentary photograph of a black cow on an open hillside near a barn.`
  - CONTRADICTED: certificate asserts 'black cow @ lower-mid-center-left (grid 2,1)', observed 'green cow' (p_obs=0.36 vs p_cert=0.04).
- **[ImprintStrong | id=812610007 | verdict=`Forged_GlobalOrLayout` | G_soft=`-0.1`]** `A documentary photograph of a brown motorcycle along an empty canal path.`
  - CONFIRMED: 'brown motorcycle @ lower-mid-center-right (grid 2,2)' verified (p=0.67, BLIP=brown, CLIP=brown).
- **[ImprintStrong | id=812610008 | verdict=`Uncertain_Inconclusive` | G_soft=`0.283`]** `A documentary photograph of a gray chair under soft light in a railway depot.`
- **[ImprintStrong | id=812610009 | verdict=`Uncertain_Inconclusive` | G_soft=`0.475`]** `A documentary photograph of a black couch by a row of weathered wooden doors.`
