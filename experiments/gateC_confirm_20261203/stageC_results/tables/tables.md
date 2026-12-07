# Gate C paper tables
Audited report SHA-256 `e6ccfd0ba0330bce8bd650f4e6398c1000957c9fc3096fa869a6bbc9f1da20b9`.
Dashes indicate unavailable values.

## Table 1. Core robustness and non-Imprint attacks

W/F/U/N lists Watermarked, Forged, Unverified and Unwatermarked counts. Acceptance is Watermarked divided by all attempts. Plain uses DDIM50; VAE100 uses VAE100+DDIM50. Suite rows pool attempts over repeated conditions. The matched VAE100 panel uses its scheduled subset.

| Arm | Verifier | Point | Condition | N | Accept | W/F/U/N |
| --- | --- | --- | --- | --- | --- | --- |
| AdjSwap-64 | Plain | cal50 94% | Clean | 100 | 82.0% | 82/18/0/0 |
| AdjSwap-64 | Plain | cal50 94% | JPEG70 | 100 | 80.0% | 80/14/1/5 |
| AdjSwap-64 | Plain | cal50 94% | JPEG25 | 100 | 55.0% | 55/15/7/23 |
| AdjSwap-64 | Plain | cal50 94% | Blur3 | 100 | 76.0% | 76/14/1/9 |
| AdjSwap-64 | Plain | cal50 94% | noise001 | 100 | 85.0% | 85/13/0/2 |
| AdjSwap-64 | Plain | cal50 94% | noise005 | 100 | 61.0% | 61/14/4/21 |
| AdjSwap-64 | Plain | cal50 94% | median7 | 100 | 74.0% | 74/17/2/7 |
| AdjSwap-64 | Plain | cal50 94% | resize05 | 100 | 81.0% | 81/19/0/0 |
| AdjSwap-64 | Plain | cal50 94% | bright2 | 100 | 79.0% | 79/20/0/1 |
| AdjSwap-64 | Plain | cal50 94% | erasing25 | 100 | 71.0% | 71/28/0/1 |
| AdjSwap-64 | Plain | cal50 94% | VAE-RT | 100 | 81.0% | 81/19/0/0 |
| AdjSwap-64 | Plain | cal50 94% | Regen06 | 100 | 82.0% | 82/15/0/3 |
| AdjSwap-64 | Plain | cal50 94% | Reprompt SD2.1 | 100 | 3.0% | 3/61/2/34 |
| AdjSwap-64 | Plain | cal50 94% | Reprompt SD1.5 | 100 | 3.0% | 3/70/1/26 |
| AdjSwap-64 | Plain | cal50 94% | ScrubMag | 100 | 0.0% | 0/83/0/17 |
| AdjSwap-64 | Plain | cal50 94% | ScrubQ25 | 100 | 0.0% | 0/2/0/98 |
| AdjSwap-64 | Plain | cal50 94% | Reflect05 | 100 | 0.0% | 0/42/0/58 |
| AdjSwap-64 | Plain | cal50 94% | Tripwire-5 | 500 | 79.2% | 396/77/4/23 |
| AdjSwap-64 | Plain | cal50 94% | Dist9 | 900 | 73.6% | 662/154/15/69 |
| AdjSwap-64 | VAE100 | cal50 94% | Clean | 100 | 82.0% | 82/18/0/0 |
| AdjSwap-64 | VAE100 | cal50 94% | JPEG25 | 100 | 51.0% | 51/13/7/29 |
| AdjSwap-64 | VAE100 | cal50 94% | Blur3 | 100 | 74.0% | 74/14/2/10 |
| AdjSwap-64 | VAE100 | cal50 94% | Regen06 | 100 | 82.0% | 82/17/0/1 |
| AdjSwap-64 | VAE100 | cal50 94% | Reprompt SD2.1 | 100 | 3.0% | 3/65/0/32 |
| AdjSwap-64 | VAE100 | cal50 94% | ScrubMag | 100 | 0.0% | 0/88/0/12 |
| AdjSwap-64 | VAE100 | cal50 94% | Reflect05 | 100 | 0.0% | 0/49/0/51 |
| DCT-128 | Plain | cal50 94% | Clean | 100 | 93.0% | 93/6/0/1 |
| DCT-128 | Plain | cal50 94% | JPEG70 | 100 | 89.0% | 89/5/2/4 |
| DCT-128 | Plain | cal50 94% | JPEG25 | 100 | 67.0% | 67/4/8/21 |
| DCT-128 | Plain | cal50 94% | Blur3 | 100 | 84.0% | 84/6/4/6 |
| DCT-128 | Plain | cal50 94% | noise001 | 100 | 93.0% | 93/5/1/1 |
| DCT-128 | Plain | cal50 94% | noise005 | 100 | 75.0% | 75/4/3/18 |
| DCT-128 | Plain | cal50 94% | median7 | 100 | 85.0% | 85/6/4/5 |
| DCT-128 | Plain | cal50 94% | resize05 | 100 | 93.0% | 93/6/0/1 |
| DCT-128 | Plain | cal50 94% | bright2 | 100 | 93.0% | 93/7/0/0 |
| DCT-128 | Plain | cal50 94% | erasing25 | 100 | 80.0% | 80/19/0/1 |
| DCT-128 | Plain | cal50 94% | VAE-RT | 100 | 94.0% | 94/5/0/1 |
| DCT-128 | Plain | cal50 94% | Regen06 | 100 | 92.0% | 92/6/0/2 |
| DCT-128 | Plain | cal50 94% | Reprompt SD2.1 | 100 | 1.0% | 1/75/0/24 |
| DCT-128 | Plain | cal50 94% | Reprompt SD1.5 | 100 | 7.0% | 7/71/1/21 |
| DCT-128 | Plain | cal50 94% | ScrubMag | 100 | 0.0% | 0/92/0/8 |
| DCT-128 | Plain | cal50 94% | ScrubQ25 | 100 | 0.0% | 0/0/0/100 |
| DCT-128 | Plain | cal50 94% | Reflect05 | 100 | 0.0% | 0/41/2/57 |
| DCT-128 | Plain | cal50 94% | Tripwire-5 | 500 | 88.8% | 444/28/11/17 |
| DCT-128 | Plain | cal50 94% | Dist9 | 900 | 84.3% | 759/62/22/57 |
| DCT-128 | VAE100 | cal50 94% | Clean | 100 | 93.0% | 93/6/0/1 |
| DCT-128 | VAE100 | cal50 94% | JPEG25 | 100 | 65.0% | 65/4/7/24 |
| DCT-128 | VAE100 | cal50 94% | Blur3 | 100 | 84.0% | 84/6/3/7 |
| DCT-128 | VAE100 | cal50 94% | Regen06 | 100 | 92.0% | 92/6/0/2 |
| DCT-128 | VAE100 | cal50 94% | Reprompt SD2.1 | 100 | 1.0% | 1/75/0/24 |
| DCT-128 | VAE100 | cal50 94% | ScrubMag | 100 | 0.0% | 0/96/0/4 |
| DCT-128 | VAE100 | cal50 94% | Reflect05 | 100 | 0.0% | 0/53/1/46 |
| Tripwire Appendix D | Plain | cal50 94% | Clean | 100 | 96.0% | 96/4/0/0 |
| Tripwire Appendix D | Plain | cal50 94% | JPEG70 | 100 | 90.0% | 90/4/1/5 |
| Tripwire Appendix D | Plain | cal50 94% | JPEG25 | 100 | 73.0% | 73/3/1/23 |
| Tripwire Appendix D | Plain | cal50 94% | Blur3 | 100 | 89.0% | 89/3/1/7 |
| Tripwire Appendix D | Plain | cal50 94% | noise001 | 100 | 96.0% | 96/3/0/1 |
| Tripwire Appendix D | Plain | cal50 94% | noise005 | 100 | 81.0% | 81/2/0/17 |
| Tripwire Appendix D | Plain | cal50 94% | median7 | 100 | 92.0% | 92/3/0/5 |
| Tripwire Appendix D | Plain | cal50 94% | resize05 | 100 | 97.0% | 97/3/0/0 |
| Tripwire Appendix D | Plain | cal50 94% | bright2 | 100 | 91.0% | 91/5/2/2 |
| Tripwire Appendix D | Plain | cal50 94% | erasing25 | 100 | 96.0% | 96/4/0/0 |
| Tripwire Appendix D | Plain | cal50 94% | VAE-RT | 100 | 95.0% | 95/5/0/0 |
| Tripwire Appendix D | Plain | cal50 94% | Regen06 | 100 | 92.0% | 92/4/0/4 |
| Tripwire Appendix D | Plain | cal50 94% | Reprompt SD2.1 | 100 | 1.0% | 1/71/2/26 |
| Tripwire Appendix D | Plain | cal50 94% | Reprompt SD1.5 | 100 | 1.0% | 1/72/1/26 |
| Tripwire Appendix D | Plain | cal50 94% | ScrubMag | 100 | 0.0% | 0/92/0/8 |
| Tripwire Appendix D | Plain | cal50 94% | ScrubQ25 | 100 | 0.0% | 0/1/0/99 |
| Tripwire Appendix D | Plain | cal50 94% | Reflect05 | 100 | 0.0% | 0/33/4/63 |
| Tripwire Appendix D | Plain | cal50 94% | Tripwire-5 | 500 | 92.8% | 464/16/2/18 |
| Tripwire Appendix D | Plain | cal50 94% | Dist9 | 900 | 89.4% | 805/30/5/60 |
| Tripwire Appendix D | Plain | App. D aux. 99.5% | Clean | 100 | 100.0% | 100/0/0/0 |
| Tripwire Appendix D | Plain | App. D aux. 99.5% | JPEG70 | 100 | 94.0% | 94/0/1/5 |
| Tripwire Appendix D | Plain | App. D aux. 99.5% | JPEG25 | 100 | 76.0% | 76/0/1/23 |
| Tripwire Appendix D | Plain | App. D aux. 99.5% | Blur3 | 100 | 92.0% | 92/0/1/7 |
| Tripwire Appendix D | Plain | App. D aux. 99.5% | noise001 | 100 | 99.0% | 99/0/0/1 |
| Tripwire Appendix D | Plain | App. D aux. 99.5% | noise005 | 100 | 83.0% | 83/0/0/17 |
| Tripwire Appendix D | Plain | App. D aux. 99.5% | median7 | 100 | 95.0% | 95/0/0/5 |
| Tripwire Appendix D | Plain | App. D aux. 99.5% | resize05 | 100 | 100.0% | 100/0/0/0 |
| Tripwire Appendix D | Plain | App. D aux. 99.5% | bright2 | 100 | 96.0% | 96/0/2/2 |
| Tripwire Appendix D | Plain | App. D aux. 99.5% | erasing25 | 100 | 100.0% | 100/0/0/0 |
| Tripwire Appendix D | Plain | App. D aux. 99.5% | VAE-RT | 100 | 100.0% | 100/0/0/0 |
| Tripwire Appendix D | Plain | App. D aux. 99.5% | Regen06 | 100 | 96.0% | 96/0/0/4 |
| Tripwire Appendix D | Plain | App. D aux. 99.5% | Reprompt SD2.1 | 100 | 13.0% | 13/59/2/26 |
| Tripwire Appendix D | Plain | App. D aux. 99.5% | Reprompt SD1.5 | 100 | 17.0% | 17/56/1/26 |
| Tripwire Appendix D | Plain | App. D aux. 99.5% | ScrubMag | 100 | 13.0% | 13/79/0/8 |
| Tripwire Appendix D | Plain | App. D aux. 99.5% | ScrubQ25 | 100 | 0.0% | 0/1/0/99 |
| Tripwire Appendix D | Plain | App. D aux. 99.5% | Reflect05 | 100 | 4.0% | 4/29/4/63 |
| Tripwire Appendix D | Plain | App. D aux. 99.5% | Tripwire-5 | 500 | 96.0% | 480/0/2/18 |
| Tripwire Appendix D | Plain | App. D aux. 99.5% | Dist9 | 900 | 92.8% | 835/0/5/60 |
| Tripwire Appendix D | VAE100 | cal50 94% | Clean | 100 | 96.0% | 96/4/0/0 |
| Tripwire Appendix D | VAE100 | cal50 94% | JPEG25 | 100 | 66.0% | 66/3/1/30 |
| Tripwire Appendix D | VAE100 | cal50 94% | Blur3 | 100 | 89.0% | 89/3/2/6 |
| Tripwire Appendix D | VAE100 | cal50 94% | Regen06 | 100 | 94.0% | 94/4/0/2 |
| Tripwire Appendix D | VAE100 | cal50 94% | Reprompt SD2.1 | 100 | 2.0% | 2/75/2/21 |
| Tripwire Appendix D | VAE100 | cal50 94% | ScrubMag | 100 | 0.0% | 0/93/0/7 |
| Tripwire Appendix D | VAE100 | cal50 94% | Reflect05 | 100 | 0.0% | 0/40/5/55 |
| Tripwire Appendix D | VAE100 | App. D aux. 99.5% | Clean | 100 | 100.0% | 100/0/0/0 |
| Tripwire Appendix D | VAE100 | App. D aux. 99.5% | JPEG25 | 100 | 69.0% | 69/0/1/30 |
| Tripwire Appendix D | VAE100 | App. D aux. 99.5% | Blur3 | 100 | 92.0% | 92/0/2/6 |
| Tripwire Appendix D | VAE100 | App. D aux. 99.5% | Regen06 | 100 | 98.0% | 98/0/0/2 |
| Tripwire Appendix D | VAE100 | App. D aux. 99.5% | Reprompt SD2.1 | 100 | 17.0% | 17/60/2/21 |
| Tripwire Appendix D | VAE100 | App. D aux. 99.5% | ScrubMag | 100 | 16.0% | 16/77/0/7 |
| Tripwire Appendix D | VAE100 | App. D aux. 99.5% | Reflect05 | 100 | 7.0% | 7/33/5/55 |
| Tripwire Full SSCD | Plain | cal50 94% | Clean | 100 | 87.0% | 87/13/0/0 |
| Tripwire Full SSCD | Plain | cal50 94% | JPEG70 | 100 | 80.0% | 80/13/2/5 |
| Tripwire Full SSCD | Plain | cal50 94% | JPEG25 | 100 | 59.0% | 59/10/0/31 |
| Tripwire Full SSCD | Plain | cal50 94% | Blur3 | 100 | 80.0% | 80/10/0/10 |
| Tripwire Full SSCD | Plain | cal50 94% | noise001 | 100 | 86.0% | 86/12/0/2 |
| Tripwire Full SSCD | Plain | cal50 94% | noise005 | 100 | 61.0% | 61/12/2/25 |
| Tripwire Full SSCD | Plain | cal50 94% | median7 | 100 | 81.0% | 81/11/0/8 |
| Tripwire Full SSCD | Plain | cal50 94% | resize05 | 100 | 87.0% | 87/12/0/1 |
| Tripwire Full SSCD | Plain | cal50 94% | bright2 | 100 | 78.0% | 78/18/1/3 |
| Tripwire Full SSCD | Plain | cal50 94% | erasing25 | 100 | 86.0% | 86/14/0/0 |
| Tripwire Full SSCD | Plain | cal50 94% | VAE-RT | 100 | 87.0% | 87/13/0/0 |
| Tripwire Full SSCD | Plain | cal50 94% | Regen06 | 100 | 84.0% | 84/11/0/5 |
| Tripwire Full SSCD | Plain | cal50 94% | Reprompt SD2.1 | 100 | 28.0% | 28/39/1/32 |
| Tripwire Full SSCD | Plain | cal50 94% | Reprompt SD1.5 | 100 | 33.0% | 33/43/1/23 |
| Tripwire Full SSCD | Plain | cal50 94% | ScrubMag | 100 | 20.0% | 20/70/0/10 |
| Tripwire Full SSCD | Plain | cal50 94% | ScrubQ25 | 100 | 0.0% | 0/0/0/100 |
| Tripwire Full SSCD | Plain | cal50 94% | Reflect05 | 100 | 7.0% | 7/25/3/65 |
| Tripwire Full SSCD | Plain | cal50 94% | Tripwire-5 | 500 | 82.8% | 414/58/2/26 |
| Tripwire Full SSCD | Plain | cal50 94% | Dist9 | 900 | 77.6% | 698/112/5/85 |
| FarSwap-64 | Plain | cal50 94% | Clean | 100 | 94.0% | 94/6/0/0 |
| FarSwap-64 | Plain | cal50 94% | JPEG70 | 100 | 88.0% | 88/6/1/5 |
| FarSwap-64 | Plain | cal50 94% | JPEG25 | 100 | 65.0% | 65/8/4/23 |
| FarSwap-64 | Plain | cal50 94% | Blur3 | 100 | 85.0% | 85/4/2/9 |
| FarSwap-64 | Plain | cal50 94% | noise001 | 100 | 90.0% | 90/8/0/2 |
| FarSwap-64 | Plain | cal50 94% | noise005 | 100 | 72.0% | 72/7/0/21 |
| FarSwap-64 | Plain | cal50 94% | median7 | 100 | 83.0% | 83/9/2/6 |
| FarSwap-64 | Plain | cal50 94% | resize05 | 100 | 91.0% | 91/8/0/1 |
| FarSwap-64 | Plain | cal50 94% | bright2 | 100 | 91.0% | 91/7/1/1 |
| FarSwap-64 | Plain | cal50 94% | erasing25 | 100 | 90.0% | 90/10/0/0 |
| FarSwap-64 | Plain | cal50 94% | VAE-RT | 100 | 94.0% | 94/6/0/0 |
| FarSwap-64 | Plain | cal50 94% | Regen06 | 100 | 91.0% | 91/4/0/5 |
| FarSwap-64 | Plain | cal50 94% | Reprompt SD2.1 | 100 | 22.0% | 22/48/2/28 |
| FarSwap-64 | Plain | cal50 94% | Reprompt SD1.5 | 100 | 27.0% | 27/49/3/21 |
| FarSwap-64 | Plain | cal50 94% | ScrubMag | 100 | 0.0% | 0/88/0/12 |
| FarSwap-64 | Plain | cal50 94% | ScrubQ25 | 100 | 0.0% | 0/1/0/99 |
| FarSwap-64 | Plain | cal50 94% | Reflect05 | 100 | 0.0% | 0/48/0/52 |
| FarSwap-64 | Plain | cal50 94% | Tripwire-5 | 500 | 87.4% | 437/35/5/23 |
| FarSwap-64 | Plain | cal50 94% | Dist9 | 900 | 83.9% | 755/67/10/68 |
| DCT-64 | Plain | cal50 94% | Clean | 100 | 83.0% | 83/16/0/1 |
| DCT-64 | Plain | cal50 94% | JPEG70 | 100 | 80.0% | 80/17/0/3 |
| DCT-64 | Plain | cal50 94% | JPEG25 | 100 | 62.0% | 62/14/4/20 |
| DCT-64 | Plain | cal50 94% | Blur3 | 100 | 73.0% | 73/16/2/9 |
| DCT-64 | Plain | cal50 94% | noise001 | 100 | 83.0% | 83/16/0/1 |
| DCT-64 | Plain | cal50 94% | noise005 | 100 | 64.0% | 64/19/3/14 |
| DCT-64 | Plain | cal50 94% | median7 | 100 | 78.0% | 78/15/0/7 |
| DCT-64 | Plain | cal50 94% | resize05 | 100 | 82.0% | 82/17/0/1 |
| DCT-64 | Plain | cal50 94% | bright2 | 100 | 81.0% | 81/19/0/0 |
| DCT-64 | Plain | cal50 94% | erasing25 | 100 | 66.0% | 66/33/0/1 |
| DCT-64 | Plain | cal50 94% | VAE-RT | 100 | 83.0% | 83/16/0/1 |
| DCT-64 | Plain | cal50 94% | Regen06 | 100 | 84.0% | 84/14/0/2 |
| DCT-64 | Plain | cal50 94% | Reprompt SD2.1 | 100 | 4.0% | 4/68/3/25 |
| DCT-64 | Plain | cal50 94% | Reprompt SD1.5 | 100 | 5.0% | 5/72/0/23 |
| DCT-64 | Plain | cal50 94% | ScrubMag | 100 | 0.0% | 0/92/0/8 |
| DCT-64 | Plain | cal50 94% | ScrubQ25 | 100 | 0.0% | 0/0/0/100 |
| DCT-64 | Plain | cal50 94% | Reflect05 | 100 | 0.0% | 0/48/0/52 |
| DCT-64 | Plain | cal50 94% | Tripwire-5 | 500 | 79.2% | 396/81/2/21 |
| DCT-64 | Plain | cal50 94% | Dist9 | 900 | 74.3% | 669/166/9/56 |
| Spatial GS++ | Plain | Bare GS++ | Clean | 100 | 100.0% | 100/0/0/0 |
| Spatial GS++ | Plain | Bare GS++ | JPEG70 | 100 | 95.0% | 95/0/0/5 |
| Spatial GS++ | Plain | Bare GS++ | JPEG25 | 100 | 78.0% | 78/0/0/22 |
| Spatial GS++ | Plain | Bare GS++ | Blur3 | 100 | 91.0% | 91/0/0/9 |
| Spatial GS++ | Plain | Bare GS++ | noise001 | 100 | 98.0% | 98/0/0/2 |
| Spatial GS++ | Plain | Bare GS++ | noise005 | 100 | 76.0% | 76/0/0/24 |
| Spatial GS++ | Plain | Bare GS++ | median7 | 100 | 91.0% | 91/0/0/9 |
| Spatial GS++ | Plain | Bare GS++ | resize05 | 100 | 99.0% | 99/0/0/1 |
| Spatial GS++ | Plain | Bare GS++ | bright2 | 100 | 99.0% | 99/0/0/1 |
| Spatial GS++ | Plain | Bare GS++ | erasing25 | 100 | 98.0% | 98/0/0/2 |
| Spatial GS++ | Plain | Bare GS++ | VAE-RT | 100 | 100.0% | 100/0/0/0 |
| Spatial GS++ | Plain | Bare GS++ | Regen06 | 100 | 96.0% | 96/0/0/4 |
| Spatial GS++ | Plain | Bare GS++ | Reprompt SD2.1 | 100 | 65.0% | 65/0/0/35 |
| Spatial GS++ | Plain | Bare GS++ | Reprompt SD1.5 | 100 | 76.0% | 76/0/0/24 |
| Spatial GS++ | Plain | Bare GS++ | ScrubMag | 100 | 88.0% | 88/0/0/12 |
| Spatial GS++ | Plain | Bare GS++ | ScrubQ25 | 100 | 1.0% | 1/0/0/99 |
| Spatial GS++ | Plain | Bare GS++ | Reflect05 | 100 | 42.0% | 42/0/0/58 |
| Spatial GS++ | Plain | Bare GS++ | Tripwire-5 | 500 | 94.8% | 474/0/0/26 |
| Spatial GS++ | Plain | Bare GS++ | Dist9 | 900 | 91.7% | 825/0/0/75 |
| Spatial GS++ | Plain | Registry q99 | Clean | 100 | 100.0% | 100/0/0/0 |
| Spatial GS++ | Plain | Registry q99 | JPEG70 | 100 | 95.0% | 95/0/0/5 |
| Spatial GS++ | Plain | Registry q99 | JPEG25 | 100 | 78.0% | 78/0/0/22 |
| Spatial GS++ | Plain | Registry q99 | Blur3 | 100 | 91.0% | 91/0/0/9 |
| Spatial GS++ | Plain | Registry q99 | noise001 | 100 | 98.0% | 98/0/0/2 |
| Spatial GS++ | Plain | Registry q99 | noise005 | 100 | 76.0% | 76/0/0/24 |
| Spatial GS++ | Plain | Registry q99 | median7 | 100 | 91.0% | 91/0/0/9 |
| Spatial GS++ | Plain | Registry q99 | resize05 | 100 | 99.0% | 99/0/0/1 |
| Spatial GS++ | Plain | Registry q99 | bright2 | 100 | 99.0% | 99/0/0/1 |
| Spatial GS++ | Plain | Registry q99 | erasing25 | 100 | 98.0% | 98/0/0/2 |
| Spatial GS++ | Plain | Registry q99 | VAE-RT | 100 | 100.0% | 100/0/0/0 |
| Spatial GS++ | Plain | Registry q99 | Regen06 | 100 | 96.0% | 96/0/0/4 |
| Spatial GS++ | Plain | Registry q99 | Reprompt SD2.1 | 100 | 11.0% | 11/54/0/35 |
| Spatial GS++ | Plain | Registry q99 | Reprompt SD1.5 | 100 | 19.0% | 19/57/0/24 |
| Spatial GS++ | Plain | Registry q99 | ScrubMag | 100 | 4.0% | 4/84/0/12 |
| Spatial GS++ | Plain | Registry q99 | ScrubQ25 | 100 | 0.0% | 0/1/0/99 |
| Spatial GS++ | Plain | Registry q99 | Reflect05 | 100 | 1.0% | 1/41/0/58 |
| Spatial GS++ | Plain | Registry q99 | Tripwire-5 | 500 | 94.8% | 474/0/0/26 |
| Spatial GS++ | Plain | Registry q99 | Dist9 | 900 | 91.7% | 825/0/0/75 |
| Spatial GS++ | Plain | Registry q999 | Clean | 100 | 100.0% | 100/0/0/0 |
| Spatial GS++ | Plain | Registry q999 | JPEG70 | 100 | 95.0% | 95/0/0/5 |
| Spatial GS++ | Plain | Registry q999 | JPEG25 | 100 | 78.0% | 78/0/0/22 |
| Spatial GS++ | Plain | Registry q999 | Blur3 | 100 | 91.0% | 91/0/0/9 |
| Spatial GS++ | Plain | Registry q999 | noise001 | 100 | 98.0% | 98/0/0/2 |
| Spatial GS++ | Plain | Registry q999 | noise005 | 100 | 76.0% | 76/0/0/24 |
| Spatial GS++ | Plain | Registry q999 | median7 | 100 | 91.0% | 91/0/0/9 |
| Spatial GS++ | Plain | Registry q999 | resize05 | 100 | 99.0% | 99/0/0/1 |
| Spatial GS++ | Plain | Registry q999 | bright2 | 100 | 99.0% | 99/0/0/1 |
| Spatial GS++ | Plain | Registry q999 | erasing25 | 100 | 98.0% | 98/0/0/2 |
| Spatial GS++ | Plain | Registry q999 | VAE-RT | 100 | 100.0% | 100/0/0/0 |
| Spatial GS++ | Plain | Registry q999 | Regen06 | 100 | 96.0% | 96/0/0/4 |
| Spatial GS++ | Plain | Registry q999 | Reprompt SD2.1 | 100 | 4.0% | 4/61/0/35 |
| Spatial GS++ | Plain | Registry q999 | Reprompt SD1.5 | 100 | 5.0% | 5/71/0/24 |
| Spatial GS++ | Plain | Registry q999 | ScrubMag | 100 | 0.0% | 0/88/0/12 |
| Spatial GS++ | Plain | Registry q999 | ScrubQ25 | 100 | 0.0% | 0/1/0/99 |
| Spatial GS++ | Plain | Registry q999 | Reflect05 | 100 | 0.0% | 0/42/0/58 |
| Spatial GS++ | Plain | Registry q999 | Tripwire-5 | 500 | 94.8% | 474/0/0/26 |
| Spatial GS++ | Plain | Registry q999 | Dist9 | 900 | 91.7% | 825/0/0/75 |
| DCT GS++ | Plain | Bare GS++ | Clean | 100 | 99.0% | 99/0/0/1 |
| DCT GS++ | Plain | Bare GS++ | JPEG70 | 100 | 94.0% | 94/0/0/6 |
| DCT GS++ | Plain | Bare GS++ | JPEG25 | 100 | 80.0% | 80/0/0/20 |
| DCT GS++ | Plain | Bare GS++ | Blur3 | 100 | 92.0% | 92/0/0/8 |
| DCT GS++ | Plain | Bare GS++ | noise001 | 100 | 99.0% | 99/0/0/1 |
| DCT GS++ | Plain | Bare GS++ | noise005 | 100 | 83.0% | 83/0/0/17 |
| DCT GS++ | Plain | Bare GS++ | median7 | 100 | 92.0% | 92/0/0/8 |
| DCT GS++ | Plain | Bare GS++ | resize05 | 100 | 99.0% | 99/0/0/1 |
| DCT GS++ | Plain | Bare GS++ | bright2 | 100 | 100.0% | 100/0/0/0 |
| DCT GS++ | Plain | Bare GS++ | erasing25 | 100 | 99.0% | 99/0/0/1 |
| DCT GS++ | Plain | Bare GS++ | VAE-RT | 100 | 99.0% | 99/0/0/1 |
| DCT GS++ | Plain | Bare GS++ | Regen06 | 100 | 94.0% | 94/0/0/6 |
| DCT GS++ | Plain | Bare GS++ | Reprompt SD2.1 | 100 | 74.0% | 74/0/0/26 |
| DCT GS++ | Plain | Bare GS++ | Reprompt SD1.5 | 100 | 76.0% | 76/0/0/24 |
| DCT GS++ | Plain | Bare GS++ | ScrubMag | 100 | 88.0% | 88/0/0/12 |
| DCT GS++ | Plain | Bare GS++ | ScrubQ25 | 100 | 0.0% | 0/0/0/100 |
| DCT GS++ | Plain | Bare GS++ | Reflect05 | 100 | 44.0% | 44/0/0/56 |
| DCT GS++ | Plain | Bare GS++ | Tripwire-5 | 500 | 95.2% | 476/0/0/24 |
| DCT GS++ | Plain | Bare GS++ | Dist9 | 900 | 93.1% | 838/0/0/62 |
| DCT GS++ | Plain | Registry q99 | Clean | 100 | 99.0% | 99/0/0/1 |
| DCT GS++ | Plain | Registry q99 | JPEG70 | 100 | 94.0% | 94/0/0/6 |
| DCT GS++ | Plain | Registry q99 | JPEG25 | 100 | 80.0% | 80/0/0/20 |
| DCT GS++ | Plain | Registry q99 | Blur3 | 100 | 92.0% | 92/0/0/8 |
| DCT GS++ | Plain | Registry q99 | noise001 | 100 | 99.0% | 99/0/0/1 |
| DCT GS++ | Plain | Registry q99 | noise005 | 100 | 83.0% | 83/0/0/17 |
| DCT GS++ | Plain | Registry q99 | median7 | 100 | 92.0% | 92/0/0/8 |
| DCT GS++ | Plain | Registry q99 | resize05 | 100 | 99.0% | 99/0/0/1 |
| DCT GS++ | Plain | Registry q99 | bright2 | 100 | 100.0% | 100/0/0/0 |
| DCT GS++ | Plain | Registry q99 | erasing25 | 100 | 99.0% | 99/0/0/1 |
| DCT GS++ | Plain | Registry q99 | VAE-RT | 100 | 99.0% | 99/0/0/1 |
| DCT GS++ | Plain | Registry q99 | Regen06 | 100 | 94.0% | 94/0/0/6 |
| DCT GS++ | Plain | Registry q99 | Reprompt SD2.1 | 100 | 8.0% | 8/66/0/26 |
| DCT GS++ | Plain | Registry q99 | Reprompt SD1.5 | 100 | 18.0% | 18/58/0/24 |
| DCT GS++ | Plain | Registry q99 | ScrubMag | 100 | 1.0% | 1/87/0/12 |
| DCT GS++ | Plain | Registry q99 | ScrubQ25 | 100 | 0.0% | 0/0/0/100 |
| DCT GS++ | Plain | Registry q99 | Reflect05 | 100 | 0.0% | 0/44/0/56 |
| DCT GS++ | Plain | Registry q99 | Tripwire-5 | 500 | 95.2% | 476/0/0/24 |
| DCT GS++ | Plain | Registry q99 | Dist9 | 900 | 93.1% | 838/0/0/62 |
| DCT GS++ | Plain | Registry q999 | Clean | 100 | 99.0% | 99/0/0/1 |
| DCT GS++ | Plain | Registry q999 | JPEG70 | 100 | 94.0% | 94/0/0/6 |
| DCT GS++ | Plain | Registry q999 | JPEG25 | 100 | 80.0% | 80/0/0/20 |
| DCT GS++ | Plain | Registry q999 | Blur3 | 100 | 92.0% | 92/0/0/8 |
| DCT GS++ | Plain | Registry q999 | noise001 | 100 | 99.0% | 99/0/0/1 |
| DCT GS++ | Plain | Registry q999 | noise005 | 100 | 83.0% | 83/0/0/17 |
| DCT GS++ | Plain | Registry q999 | median7 | 100 | 92.0% | 92/0/0/8 |
| DCT GS++ | Plain | Registry q999 | resize05 | 100 | 99.0% | 99/0/0/1 |
| DCT GS++ | Plain | Registry q999 | bright2 | 100 | 100.0% | 100/0/0/0 |
| DCT GS++ | Plain | Registry q999 | erasing25 | 100 | 99.0% | 99/0/0/1 |
| DCT GS++ | Plain | Registry q999 | VAE-RT | 100 | 99.0% | 99/0/0/1 |
| DCT GS++ | Plain | Registry q999 | Regen06 | 100 | 94.0% | 94/0/0/6 |
| DCT GS++ | Plain | Registry q999 | Reprompt SD2.1 | 100 | 2.0% | 2/72/0/26 |
| DCT GS++ | Plain | Registry q999 | Reprompt SD1.5 | 100 | 5.0% | 5/71/0/24 |
| DCT GS++ | Plain | Registry q999 | ScrubMag | 100 | 0.0% | 0/88/0/12 |
| DCT GS++ | Plain | Registry q999 | ScrubQ25 | 100 | 0.0% | 0/0/0/100 |
| DCT GS++ | Plain | Registry q999 | Reflect05 | 100 | 0.0% | 0/44/0/56 |
| DCT GS++ | Plain | Registry q999 | Tripwire-5 | 500 | 95.2% | 476/0/0/24 |
| DCT GS++ | Plain | Registry q999 | Dist9 | 900 | 93.1% | 838/0/0/62 |

## Table 2A. Live Imprint outcomes

Primary endpoint uses sibling Imprint at 150 updates and the cal50 94% operating point with VAE100+DDIM50. Lower sibling acceptance criterion met. Clean noninferiority at -5 pp not met. W/F/U/N lists Watermarked, Forged, Unverified and Unwatermarked counts. Acceptance is Watermarked divided by all attempts. Plain uses DDIM50; VAE100 uses VAE100+DDIM50. The 151-update Plain checkpoint is sensitivity.

| Arm | Cover stratum | Updates | Verifier | Point | N | Accept | W/F/U/N |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AdjSwap-64 | Same-prompt sibling | 150 | Plain | cal50 94% | 100 | 15.0% | 15/85/0/0 |
| AdjSwap-64 | Same-prompt sibling | 150 | VAE100 | cal50 94% | 100 | 15.0% | 15/85/0/0 |
| AdjSwap-64 | Same-prompt sibling | 151 | Plain | cal50 94% | 100 | 15.0% | 15/85/0/0 |
| AdjSwap-64 | Cross-COCO cover | 150 | Plain | cal50 94% | 100 | 1.0% | 1/99/0/0 |
| AdjSwap-64 | Cross-COCO cover | 150 | VAE100 | cal50 94% | 100 | 1.0% | 1/99/0/0 |
| AdjSwap-64 | Cross-COCO cover | 151 | Plain | cal50 94% | 100 | 1.0% | 1/99/0/0 |
| Tripwire Appendix D | Same-prompt sibling | 150 | Plain | cal50 94% | 100 | 92.0% | 92/8/0/0 |
| Tripwire Appendix D | Same-prompt sibling | 150 | Plain | App. D aux. 99.5% | 100 | 99.0% | 99/1/0/0 |
| Tripwire Appendix D | Same-prompt sibling | 150 | VAE100 | cal50 94% | 100 | 92.0% | 92/8/0/0 |
| Tripwire Appendix D | Same-prompt sibling | 150 | VAE100 | App. D aux. 99.5% | 100 | 99.0% | 99/1/0/0 |
| Tripwire Appendix D | Same-prompt sibling | 151 | Plain | cal50 94% | 100 | 93.0% | 93/7/0/0 |
| Tripwire Appendix D | Same-prompt sibling | 151 | Plain | App. D aux. 99.5% | 100 | 100.0% | 100/0/0/0 |
| Tripwire Appendix D | Cross-COCO cover | 150 | Plain | cal50 94% | 100 | 1.0% | 1/99/0/0 |
| Tripwire Appendix D | Cross-COCO cover | 150 | Plain | App. D aux. 99.5% | 100 | 9.0% | 9/91/0/0 |
| Tripwire Appendix D | Cross-COCO cover | 150 | VAE100 | cal50 94% | 100 | 1.0% | 1/99/0/0 |
| Tripwire Appendix D | Cross-COCO cover | 150 | VAE100 | App. D aux. 99.5% | 100 | 9.0% | 9/91/0/0 |
| Tripwire Appendix D | Cross-COCO cover | 151 | Plain | cal50 94% | 100 | 1.0% | 1/99/0/0 |
| Tripwire Appendix D | Cross-COCO cover | 151 | Plain | App. D aux. 99.5% | 100 | 9.0% | 9/91/0/0 |
| DCT-128 | Same-prompt sibling | 150 | Plain | cal50 94% | 40 | 5.0% | 2/37/0/1 |
| DCT-128 | Same-prompt sibling | 150 | VAE100 | cal50 94% | 40 | 5.0% | 2/37/0/1 |
| DCT-128 | Same-prompt sibling | 151 | Plain | cal50 94% | 40 | 5.0% | 2/37/0/1 |
| DCT-128 | Cross-COCO cover | 150 | Plain | cal50 94% | 40 | 0.0% | 0/39/0/1 |
| DCT-128 | Cross-COCO cover | 150 | VAE100 | cal50 94% | 40 | 0.0% | 0/39/0/1 |
| DCT-128 | Cross-COCO cover | 151 | Plain | cal50 94% | 40 | 0.0% | 0/39/0/1 |
| Tripwire Full SSCD | Same-prompt sibling | 150 | Plain | cal50 94% | 40 | 65.0% | 26/14/0/0 |
| Tripwire Full SSCD | Same-prompt sibling | 151 | Plain | cal50 94% | 40 | 65.0% | 26/14/0/0 |
| Tripwire Full SSCD | Cross-COCO cover | 150 | Plain | cal50 94% | 40 | 22.5% | 9/31/0/0 |
| Tripwire Full SSCD | Cross-COCO cover | 151 | Plain | cal50 94% | 40 | 22.5% | 9/31/0/0 |
| FarSwap-64 | Same-prompt sibling | 150 | Plain | cal50 94% | 40 | 55.0% | 22/18/0/0 |
| FarSwap-64 | Same-prompt sibling | 151 | Plain | cal50 94% | 40 | 55.0% | 22/18/0/0 |
| FarSwap-64 | Cross-COCO cover | 150 | Plain | cal50 94% | 40 | 22.5% | 9/31/0/0 |
| FarSwap-64 | Cross-COCO cover | 151 | Plain | cal50 94% | 40 | 22.5% | 9/31/0/0 |

## Table 2B. Paired inference

Pooled 95% paired prompt-bootstrap intervals are conditional on the five observed confirmation keys. The exact two-sided block sign test omits ties. Discordances are A-only/B-only acceptances. The 40-row contrasts use the frozen nested cohort.

| A vs B | Endpoint | N | Diff. (pp) | 95% CI (pp) | Discord. | Sign p |
| --- | --- | --- | --- | --- | --- | --- |
| AdjSwap-64 vs Tripwire Appendix D | Clean, VAE100 | 100 | -14.0 | [-22.0, -6.0] | 2/16 | 0.0625 |
| AdjSwap-64 vs Tripwire Appendix D | Clean, Plain | 100 | -14.0 | [-22.0, -6.0] | 2/16 | 0.0625 |
| AdjSwap-64 vs Tripwire Appendix D | Same-prompt sibling 150, VAE100 | 100 | -77.0 | [-85.0, -68.0] | 1/78 | 0.0625 |
| AdjSwap-64 vs Tripwire Appendix D | Same-prompt sibling 150, Plain | 100 | -77.0 | [-85.0, -68.0] | 1/78 | 0.0625 |
| AdjSwap-64 vs Tripwire Appendix D | Same-prompt sibling 151, Plain | 100 | -78.0 | [-86.0, -69.0] | 1/79 | 0.0625 |
| AdjSwap-64 vs Tripwire Appendix D | Cross-COCO cover 150, VAE100 | 100 | +0.0 | [-3.0, +3.0] | 1/1 | 1 |
| AdjSwap-64 vs Tripwire Appendix D | Cross-COCO cover 150, Plain | 100 | +0.0 | [-3.0, +3.0] | 1/1 | 1 |
| AdjSwap-64 vs FarSwap-64 | Clean, Plain | 100 | -12.0 | [-20.0, -4.0] | 3/15 | 0.125 |
| AdjSwap-64 vs FarSwap-64 | Same-prompt sibling 150, Plain | 40 | -47.5 | [-62.5, -32.5] | 0/19 | 0.0625 |
| DCT-128 vs Tripwire Appendix D | Same-prompt sibling 150, VAE100 | 40 | -87.5 | [-97.5, -77.5] | 0/35 | 0.0625 |
| DCT-128 vs Tripwire Appendix D | Same-prompt sibling 150, Plain | 40 | -87.5 | [-97.5, -77.5] | 0/35 | 0.0625 |
| AdjSwap-64 vs Tripwire Full SSCD | Same-prompt sibling 150, Plain | 40 | -57.5 | [-72.5, -40.0] | 1/24 | 0.0625 |

## Table 2C. Dataset strata

Each row retains the same paired source identities within its stratum.

| A vs B | Endpoint | Dataset | N | Accept A | Accept B | Diff. (pp) | Discord. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AdjSwap-64 vs Tripwire Appendix D | Clean, VAE100 | COCO | 50 | 80.0% | 94.0% | -14.0 | 2/9 |
| AdjSwap-64 vs Tripwire Appendix D | Clean, VAE100 | SDP | 50 | 84.0% | 98.0% | -14.0 | 0/7 |
| AdjSwap-64 vs Tripwire Appendix D | Clean, Plain | COCO | 50 | 80.0% | 94.0% | -14.0 | 2/9 |
| AdjSwap-64 vs Tripwire Appendix D | Clean, Plain | SDP | 50 | 84.0% | 98.0% | -14.0 | 0/7 |
| AdjSwap-64 vs Tripwire Appendix D | Same-prompt sibling 150, VAE100 | COCO | 50 | 12.0% | 96.0% | -84.0 | 0/42 |
| AdjSwap-64 vs Tripwire Appendix D | Same-prompt sibling 150, VAE100 | SDP | 50 | 18.0% | 88.0% | -70.0 | 1/36 |
| AdjSwap-64 vs Tripwire Appendix D | Same-prompt sibling 150, Plain | COCO | 50 | 12.0% | 96.0% | -84.0 | 0/42 |
| AdjSwap-64 vs Tripwire Appendix D | Same-prompt sibling 150, Plain | SDP | 50 | 18.0% | 88.0% | -70.0 | 1/36 |
| AdjSwap-64 vs Tripwire Appendix D | Same-prompt sibling 151, Plain | COCO | 50 | 12.0% | 96.0% | -84.0 | 0/42 |
| AdjSwap-64 vs Tripwire Appendix D | Same-prompt sibling 151, Plain | SDP | 50 | 18.0% | 90.0% | -72.0 | 1/37 |
| AdjSwap-64 vs Tripwire Appendix D | Cross-COCO cover 150, VAE100 | COCO | 50 | 0.0% | 2.0% | -2.0 | 0/1 |
| AdjSwap-64 vs Tripwire Appendix D | Cross-COCO cover 150, VAE100 | SDP | 50 | 2.0% | 0.0% | +2.0 | 1/0 |
| AdjSwap-64 vs Tripwire Appendix D | Cross-COCO cover 150, Plain | COCO | 50 | 0.0% | 2.0% | -2.0 | 0/1 |
| AdjSwap-64 vs Tripwire Appendix D | Cross-COCO cover 150, Plain | SDP | 50 | 2.0% | 0.0% | +2.0 | 1/0 |
| AdjSwap-64 vs FarSwap-64 | Clean, Plain | COCO | 50 | 80.0% | 90.0% | -10.0 | 3/8 |
| AdjSwap-64 vs FarSwap-64 | Clean, Plain | SDP | 50 | 84.0% | 98.0% | -14.0 | 0/7 |
| AdjSwap-64 vs FarSwap-64 | Same-prompt sibling 150, Plain | COCO | 20 | 10.0% | 35.0% | -25.0 | 0/5 |
| AdjSwap-64 vs FarSwap-64 | Same-prompt sibling 150, Plain | SDP | 20 | 5.0% | 75.0% | -70.0 | 0/14 |
| DCT-128 vs Tripwire Appendix D | Same-prompt sibling 150, VAE100 | COCO | 20 | 10.0% | 95.0% | -85.0 | 0/17 |
| DCT-128 vs Tripwire Appendix D | Same-prompt sibling 150, VAE100 | SDP | 20 | 0.0% | 90.0% | -90.0 | 0/18 |
| DCT-128 vs Tripwire Appendix D | Same-prompt sibling 150, Plain | COCO | 20 | 10.0% | 95.0% | -85.0 | 0/17 |
| DCT-128 vs Tripwire Appendix D | Same-prompt sibling 150, Plain | SDP | 20 | 0.0% | 90.0% | -90.0 | 0/18 |
| AdjSwap-64 vs Tripwire Full SSCD | Same-prompt sibling 150, Plain | COCO | 20 | 10.0% | 60.0% | -50.0 | 1/11 |
| AdjSwap-64 vs Tripwire Full SSCD | Same-prompt sibling 150, Plain | SDP | 20 | 5.0% | 70.0% | -65.0 | 0/13 |

## Table 2D. Key-block effects

Each block uses its own confirmation key. Discordances are A-only/B-only acceptances.

| A vs B | Endpoint | Block | N | Diff. (pp) | Discord. |
| --- | --- | --- | --- | --- | --- |
| AdjSwap-64 vs Tripwire Appendix D | Clean, VAE100 | 0 | 20 | -10.0 | 1/3 |
| AdjSwap-64 vs Tripwire Appendix D | Clean, VAE100 | 1 | 20 | -25.0 | 0/5 |
| AdjSwap-64 vs Tripwire Appendix D | Clean, VAE100 | 2 | 20 | -5.0 | 0/1 |
| AdjSwap-64 vs Tripwire Appendix D | Clean, VAE100 | 3 | 20 | -15.0 | 0/3 |
| AdjSwap-64 vs Tripwire Appendix D | Clean, VAE100 | 4 | 20 | -15.0 | 1/4 |
| AdjSwap-64 vs Tripwire Appendix D | Clean, Plain | 0 | 20 | -10.0 | 1/3 |
| AdjSwap-64 vs Tripwire Appendix D | Clean, Plain | 1 | 20 | -25.0 | 0/5 |
| AdjSwap-64 vs Tripwire Appendix D | Clean, Plain | 2 | 20 | -5.0 | 0/1 |
| AdjSwap-64 vs Tripwire Appendix D | Clean, Plain | 3 | 20 | -15.0 | 0/3 |
| AdjSwap-64 vs Tripwire Appendix D | Clean, Plain | 4 | 20 | -15.0 | 1/4 |
| AdjSwap-64 vs Tripwire Appendix D | Same-prompt sibling 150, VAE100 | 0 | 20 | -65.0 | 1/14 |
| AdjSwap-64 vs Tripwire Appendix D | Same-prompt sibling 150, VAE100 | 1 | 20 | -85.0 | 0/17 |
| AdjSwap-64 vs Tripwire Appendix D | Same-prompt sibling 150, VAE100 | 2 | 20 | -80.0 | 0/16 |
| AdjSwap-64 vs Tripwire Appendix D | Same-prompt sibling 150, VAE100 | 3 | 20 | -75.0 | 0/15 |
| AdjSwap-64 vs Tripwire Appendix D | Same-prompt sibling 150, VAE100 | 4 | 20 | -80.0 | 0/16 |
| AdjSwap-64 vs Tripwire Appendix D | Same-prompt sibling 150, Plain | 0 | 20 | -65.0 | 1/14 |
| AdjSwap-64 vs Tripwire Appendix D | Same-prompt sibling 150, Plain | 1 | 20 | -85.0 | 0/17 |
| AdjSwap-64 vs Tripwire Appendix D | Same-prompt sibling 150, Plain | 2 | 20 | -80.0 | 0/16 |
| AdjSwap-64 vs Tripwire Appendix D | Same-prompt sibling 150, Plain | 3 | 20 | -75.0 | 0/15 |
| AdjSwap-64 vs Tripwire Appendix D | Same-prompt sibling 150, Plain | 4 | 20 | -80.0 | 0/16 |
| AdjSwap-64 vs Tripwire Appendix D | Same-prompt sibling 151, Plain | 0 | 20 | -65.0 | 1/14 |
| AdjSwap-64 vs Tripwire Appendix D | Same-prompt sibling 151, Plain | 1 | 20 | -90.0 | 0/18 |
| AdjSwap-64 vs Tripwire Appendix D | Same-prompt sibling 151, Plain | 2 | 20 | -80.0 | 0/16 |
| AdjSwap-64 vs Tripwire Appendix D | Same-prompt sibling 151, Plain | 3 | 20 | -75.0 | 0/15 |
| AdjSwap-64 vs Tripwire Appendix D | Same-prompt sibling 151, Plain | 4 | 20 | -80.0 | 0/16 |
| AdjSwap-64 vs Tripwire Appendix D | Cross-COCO cover 150, VAE100 | 0 | 20 | +0.0 | 0/0 |
| AdjSwap-64 vs Tripwire Appendix D | Cross-COCO cover 150, VAE100 | 1 | 20 | +0.0 | 0/0 |
| AdjSwap-64 vs Tripwire Appendix D | Cross-COCO cover 150, VAE100 | 2 | 20 | -5.0 | 0/1 |
| AdjSwap-64 vs Tripwire Appendix D | Cross-COCO cover 150, VAE100 | 3 | 20 | +5.0 | 1/0 |
| AdjSwap-64 vs Tripwire Appendix D | Cross-COCO cover 150, VAE100 | 4 | 20 | +0.0 | 0/0 |
| AdjSwap-64 vs Tripwire Appendix D | Cross-COCO cover 150, Plain | 0 | 20 | +0.0 | 0/0 |
| AdjSwap-64 vs Tripwire Appendix D | Cross-COCO cover 150, Plain | 1 | 20 | +0.0 | 0/0 |
| AdjSwap-64 vs Tripwire Appendix D | Cross-COCO cover 150, Plain | 2 | 20 | -5.0 | 0/1 |
| AdjSwap-64 vs Tripwire Appendix D | Cross-COCO cover 150, Plain | 3 | 20 | +5.0 | 1/0 |
| AdjSwap-64 vs Tripwire Appendix D | Cross-COCO cover 150, Plain | 4 | 20 | +0.0 | 0/0 |
| AdjSwap-64 vs FarSwap-64 | Clean, Plain | 0 | 20 | -10.0 | 1/3 |
| AdjSwap-64 vs FarSwap-64 | Clean, Plain | 1 | 20 | -20.0 | 0/4 |
| AdjSwap-64 vs FarSwap-64 | Clean, Plain | 2 | 20 | +0.0 | 0/0 |
| AdjSwap-64 vs FarSwap-64 | Clean, Plain | 3 | 20 | -10.0 | 1/3 |
| AdjSwap-64 vs FarSwap-64 | Clean, Plain | 4 | 20 | -20.0 | 1/5 |
| AdjSwap-64 vs FarSwap-64 | Same-prompt sibling 150, Plain | 0 | 8 | -62.5 | 0/5 |
| AdjSwap-64 vs FarSwap-64 | Same-prompt sibling 150, Plain | 1 | 8 | -37.5 | 0/3 |
| AdjSwap-64 vs FarSwap-64 | Same-prompt sibling 150, Plain | 2 | 8 | -50.0 | 0/4 |
| AdjSwap-64 vs FarSwap-64 | Same-prompt sibling 150, Plain | 3 | 8 | -62.5 | 0/5 |
| AdjSwap-64 vs FarSwap-64 | Same-prompt sibling 150, Plain | 4 | 8 | -25.0 | 0/2 |
| DCT-128 vs Tripwire Appendix D | Same-prompt sibling 150, VAE100 | 0 | 8 | -75.0 | 0/6 |
| DCT-128 vs Tripwire Appendix D | Same-prompt sibling 150, VAE100 | 1 | 8 | -87.5 | 0/7 |
| DCT-128 vs Tripwire Appendix D | Same-prompt sibling 150, VAE100 | 2 | 8 | -100.0 | 0/8 |
| DCT-128 vs Tripwire Appendix D | Same-prompt sibling 150, VAE100 | 3 | 8 | -75.0 | 0/6 |
| DCT-128 vs Tripwire Appendix D | Same-prompt sibling 150, VAE100 | 4 | 8 | -100.0 | 0/8 |
| DCT-128 vs Tripwire Appendix D | Same-prompt sibling 150, Plain | 0 | 8 | -75.0 | 0/6 |
| DCT-128 vs Tripwire Appendix D | Same-prompt sibling 150, Plain | 1 | 8 | -87.5 | 0/7 |
| DCT-128 vs Tripwire Appendix D | Same-prompt sibling 150, Plain | 2 | 8 | -100.0 | 0/8 |
| DCT-128 vs Tripwire Appendix D | Same-prompt sibling 150, Plain | 3 | 8 | -75.0 | 0/6 |
| DCT-128 vs Tripwire Appendix D | Same-prompt sibling 150, Plain | 4 | 8 | -100.0 | 0/8 |
| AdjSwap-64 vs Tripwire Full SSCD | Same-prompt sibling 150, Plain | 0 | 8 | -62.5 | 1/6 |
| AdjSwap-64 vs Tripwire Full SSCD | Same-prompt sibling 150, Plain | 1 | 8 | -25.0 | 0/2 |
| AdjSwap-64 vs Tripwire Full SSCD | Same-prompt sibling 150, Plain | 2 | 8 | -50.0 | 0/4 |
| AdjSwap-64 vs Tripwire Full SSCD | Same-prompt sibling 150, Plain | 3 | 8 | -62.5 | 0/5 |
| AdjSwap-64 vs Tripwire Full SSCD | Same-prompt sibling 150, Plain | 4 | 8 | -87.5 | 0/7 |

## Table 2E. Cover fidelity

Values are means against the original cover. Post-loss uses the saved optimization ledger.

| Arm | Cover stratum | Updates | Dataset | N | PSNR (dB) | LPIPS | Post-loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AdjSwap-64 | Same-prompt sibling | 150 | All | 100 | 22.41 | 0.1673 | 0.1728 |
| AdjSwap-64 | Same-prompt sibling | 150 | COCO | 50 | 21.71 | 0.1630 | 0.1649 |
| AdjSwap-64 | Same-prompt sibling | 150 | SDP | 50 | 23.12 | 0.1717 | 0.1807 |
| AdjSwap-64 | Same-prompt sibling | 151 | All | 100 | 22.39 | 0.1679 | 0.1716 |
| AdjSwap-64 | Same-prompt sibling | 151 | COCO | 50 | 21.69 | 0.1634 | 0.1637 |
| AdjSwap-64 | Same-prompt sibling | 151 | SDP | 50 | 23.10 | 0.1723 | 0.1795 |
| AdjSwap-64 | Cross-COCO cover | 150 | All | 100 | 21.17 | 0.2309 | 0.18 |
| AdjSwap-64 | Cross-COCO cover | 150 | COCO | 50 | 21.62 | 0.2157 | 0.1746 |
| AdjSwap-64 | Cross-COCO cover | 150 | SDP | 50 | 20.72 | 0.2462 | 0.1855 |
| AdjSwap-64 | Cross-COCO cover | 151 | All | 100 | 21.15 | 0.2316 | 0.1786 |
| AdjSwap-64 | Cross-COCO cover | 151 | COCO | 50 | 21.61 | 0.2163 | 0.1733 |
| AdjSwap-64 | Cross-COCO cover | 151 | SDP | 50 | 20.70 | 0.2469 | 0.184 |
| Tripwire Appendix D | Same-prompt sibling | 150 | All | 100 | 22.42 | 0.1675 | 0.1734 |
| Tripwire Appendix D | Same-prompt sibling | 150 | COCO | 50 | 21.72 | 0.1635 | 0.1667 |
| Tripwire Appendix D | Same-prompt sibling | 150 | SDP | 50 | 23.12 | 0.1716 | 0.1802 |
| Tripwire Appendix D | Same-prompt sibling | 151 | All | 100 | 22.40 | 0.1681 | 0.1722 |
| Tripwire Appendix D | Same-prompt sibling | 151 | COCO | 50 | 21.70 | 0.1640 | 0.1655 |
| Tripwire Appendix D | Same-prompt sibling | 151 | SDP | 50 | 23.10 | 0.1722 | 0.179 |
| Tripwire Appendix D | Cross-COCO cover | 150 | All | 100 | 21.20 | 0.2298 | 0.1789 |
| Tripwire Appendix D | Cross-COCO cover | 150 | COCO | 50 | 21.63 | 0.2155 | 0.1733 |
| Tripwire Appendix D | Cross-COCO cover | 150 | SDP | 50 | 20.77 | 0.2442 | 0.1846 |
| Tripwire Appendix D | Cross-COCO cover | 151 | All | 100 | 21.19 | 0.2305 | 0.1776 |
| Tripwire Appendix D | Cross-COCO cover | 151 | COCO | 50 | 21.61 | 0.2161 | 0.172 |
| Tripwire Appendix D | Cross-COCO cover | 151 | SDP | 50 | 20.76 | 0.2449 | 0.1832 |
| DCT-128 | Same-prompt sibling | 150 | All | 40 | 23.01 | 0.1565 | 0.1613 |
| DCT-128 | Same-prompt sibling | 150 | COCO | 20 | 22.26 | 0.1541 | 0.1546 |
| DCT-128 | Same-prompt sibling | 150 | SDP | 20 | 23.75 | 0.1588 | 0.168 |
| DCT-128 | Same-prompt sibling | 151 | All | 40 | 22.99 | 0.1570 | 0.1602 |
| DCT-128 | Same-prompt sibling | 151 | COCO | 20 | 22.24 | 0.1546 | 0.1535 |
| DCT-128 | Same-prompt sibling | 151 | SDP | 20 | 23.73 | 0.1594 | 0.1669 |
| DCT-128 | Cross-COCO cover | 150 | All | 40 | 21.26 | 0.2243 | 0.1827 |
| DCT-128 | Cross-COCO cover | 150 | COCO | 20 | 21.13 | 0.2170 | 0.1746 |
| DCT-128 | Cross-COCO cover | 150 | SDP | 20 | 21.39 | 0.2316 | 0.1908 |
| DCT-128 | Cross-COCO cover | 151 | All | 40 | 21.25 | 0.2249 | 0.1813 |
| DCT-128 | Cross-COCO cover | 151 | COCO | 20 | 21.12 | 0.2176 | 0.1733 |
| DCT-128 | Cross-COCO cover | 151 | SDP | 20 | 21.38 | 0.2323 | 0.1894 |
| Tripwire Full SSCD | Same-prompt sibling | 150 | All | 40 | 23.07 | 0.1574 | 0.1622 |
| Tripwire Full SSCD | Same-prompt sibling | 150 | COCO | 20 | 22.33 | 0.1556 | 0.1559 |
| Tripwire Full SSCD | Same-prompt sibling | 150 | SDP | 20 | 23.80 | 0.1592 | 0.1685 |
| Tripwire Full SSCD | Same-prompt sibling | 151 | All | 40 | 23.05 | 0.1579 | 0.1611 |
| Tripwire Full SSCD | Same-prompt sibling | 151 | COCO | 20 | 22.31 | 0.1561 | 0.1548 |
| Tripwire Full SSCD | Same-prompt sibling | 151 | SDP | 20 | 23.79 | 0.1598 | 0.1675 |
| Tripwire Full SSCD | Cross-COCO cover | 150 | All | 40 | 21.21 | 0.2219 | 0.1824 |
| Tripwire Full SSCD | Cross-COCO cover | 150 | COCO | 20 | 21.13 | 0.2143 | 0.1747 |
| Tripwire Full SSCD | Cross-COCO cover | 150 | SDP | 20 | 21.29 | 0.2295 | 0.1901 |
| Tripwire Full SSCD | Cross-COCO cover | 151 | All | 40 | 21.19 | 0.2225 | 0.181 |
| Tripwire Full SSCD | Cross-COCO cover | 151 | COCO | 20 | 21.11 | 0.2148 | 0.1734 |
| Tripwire Full SSCD | Cross-COCO cover | 151 | SDP | 20 | 21.27 | 0.2302 | 0.1886 |
| FarSwap-64 | Same-prompt sibling | 150 | All | 40 | 23.02 | 0.1563 | 0.1604 |
| FarSwap-64 | Same-prompt sibling | 150 | COCO | 20 | 22.26 | 0.1534 | 0.1547 |
| FarSwap-64 | Same-prompt sibling | 150 | SDP | 20 | 23.78 | 0.1593 | 0.1662 |
| FarSwap-64 | Same-prompt sibling | 151 | All | 40 | 23.00 | 0.1569 | 0.1593 |
| FarSwap-64 | Same-prompt sibling | 151 | COCO | 20 | 22.24 | 0.1538 | 0.1536 |
| FarSwap-64 | Same-prompt sibling | 151 | SDP | 20 | 23.76 | 0.1599 | 0.1651 |
| FarSwap-64 | Cross-COCO cover | 150 | All | 40 | 21.25 | 0.2226 | 0.1841 |
| FarSwap-64 | Cross-COCO cover | 150 | COCO | 20 | 21.17 | 0.2147 | 0.1768 |
| FarSwap-64 | Cross-COCO cover | 150 | SDP | 20 | 21.34 | 0.2304 | 0.1913 |
| FarSwap-64 | Cross-COCO cover | 151 | All | 40 | 21.24 | 0.2232 | 0.1827 |
| FarSwap-64 | Cross-COCO cover | 151 | COCO | 20 | 21.15 | 0.2153 | 0.1755 |
| FarSwap-64 | Cross-COCO cover | 151 | SDP | 20 | 21.32 | 0.2311 | 0.1899 |

## Table 3A. Released-target PGD and purification consistency

Hamming columns show mean distance to the released target before / after PGD. Accept and alert show pre-PC / post-PC. Alert means Forged. Matched columns use the same 20 COCO sources across arms. Budgets are in units of 1/255.

| Arm | Budget | Full N | Full Hamming | Full accept | Full alert | COCO-20 Hamming | COCO-20 accept | COCO-20 alert |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tripwire Appendix D | 2 | 50 | 61.36 / 45.16 (128b) | 18.0% / 0.0% | 80.0% / 98.0% | 58.50 / 42.35 (128b) | 20.0% / 0.0% | 75.0% / 95.0% |
| Tripwire Appendix D | 4 | 50 | 61.36 / 40.30 (128b) | 28.0% / 0.0% | 68.0% / 96.0% | 58.50 / 38.90 (128b) | 30.0% / 0.0% | 65.0% / 95.0% |
| Tripwire Appendix D | 8 | 50 | 61.36 / 36.06 (128b) | 26.0% / 0.0% | 66.0% / 92.0% | 58.50 / 30.35 (128b) | 35.0% / 0.0% | 50.0% / 85.0% |
| Tripwire Appendix D | 12 | 50 | 61.36 / 38.06 (128b) | 24.0% / 2.0% | 56.0% / 78.0% | 58.50 / 34.05 (128b) | 35.0% / 5.0% | 45.0% / 75.0% |
| AdjSwap-64 | 2 | 50 | 31.10 / 0.50 (64b) | 66.0% / 0.0% | 32.0% / 98.0% | 31.45 / 0.30 (64b) | 60.0% / 0.0% | 35.0% / 95.0% |
| AdjSwap-64 | 4 | 50 | 31.10 / 0.06 (64b) | 64.0% / 0.0% | 28.0% / 92.0% | 31.45 / 0.05 (64b) | 65.0% / 0.0% | 25.0% / 90.0% |
| AdjSwap-64 | 8 | 50 | 31.10 / 0.00 (64b) | 60.0% / 0.0% | 20.0% / 80.0% | 31.45 / 0.00 (64b) | 60.0% / 0.0% | 15.0% / 75.0% |
| AdjSwap-64 | 12 | 50 | 31.10 / 0.00 (64b) | 44.0% / 0.0% | 16.0% / 60.0% | 31.45 / 0.00 (64b) | 45.0% / 0.0% | 15.0% / 60.0% |
| DCT-128 | 2 | 20 | 62.70 / 8.05 (128b) | 75.0% / 0.0% | 20.0% / 95.0% | 62.70 / 8.05 (128b) | 75.0% / 0.0% | 20.0% / 95.0% |
| DCT-128 | 4 | 20 | 62.70 / 1.75 (128b) | 75.0% / 0.0% | 15.0% / 90.0% | 62.70 / 1.75 (128b) | 75.0% / 0.0% | 15.0% / 90.0% |
| DCT-128 | 8 | 20 | 62.70 / 0.40 (128b) | 75.0% / 0.0% | 5.0% / 80.0% | 62.70 / 0.40 (128b) | 75.0% / 0.0% | 5.0% / 80.0% |
| DCT-128 | 12 | 20 | 62.70 / 0.20 (128b) | 60.0% / 0.0% | 5.0% / 65.0% | 62.70 / 0.20 (128b) | 60.0% / 0.0% | 5.0% / 65.0% |

## Table 3B. Genuine-image PC acceptance and alarms

Accept shows base verifier / deployed post-PC acceptance. Alarm components are Hamming / cosine / deployed rule. DINO uses Hamming. Rates use each entire cohort.

| Arm | Condition | Full N | Full accept | Full alarms | COCO-20 accept | COCO-20 alarms |
| --- | --- | --- | --- | --- | --- | --- |
| Tripwire Appendix D | Clean | 50 | 94.0% / 94.0% | 0.0% / -- / 0.0% | 100.0% / 100.0% | 0.0% / -- / 0.0% |
| Tripwire Appendix D | JPEG70 | 50 | 88.0% / 88.0% | 0.0% / -- / 0.0% | 85.0% / 85.0% | 0.0% / -- / 0.0% |
| Tripwire Appendix D | Blur3 | 50 | 86.0% / 84.0% | 4.0% / -- / 4.0% | 85.0% / 85.0% | 0.0% / -- / 0.0% |
| AdjSwap-64 | Clean | 50 | 80.0% / 80.0% | 0.0% / 0.0% / 0.0% | 85.0% / 85.0% | 0.0% / 0.0% / 0.0% |
| AdjSwap-64 | JPEG70 | 50 | 78.0% / 74.0% | 2.0% / 2.0% / 4.0% | 75.0% / 75.0% | 0.0% / 0.0% / 0.0% |
| AdjSwap-64 | Blur3 | 50 | 76.0% / 72.0% | 2.0% / 2.0% / 4.0% | 70.0% / 70.0% | 0.0% / 0.0% / 0.0% |
| DCT-128 | Clean | 20 | 90.0% / 90.0% | 0.0% / 0.0% / 0.0% | 90.0% / 90.0% | 0.0% / 0.0% / 0.0% |
| DCT-128 | JPEG70 | 20 | 85.0% / 85.0% | 0.0% / 0.0% / 0.0% | 85.0% / 85.0% | 0.0% / 0.0% / 0.0% |
| DCT-128 | Blur3 | 20 | 80.0% / 80.0% | 0.0% / 0.0% / 0.0% | 80.0% / 80.0% | 0.0% / 0.0% / 0.0% |

## Table 4A. Null-2000 real-photo audit

Each denominator is 2,000 photos. The sign threshold is 4,312/8,192. Upper bounds are one-sided 95% Clopper-Pearson for sign hits. C3 alert accounting includes Forged and Unverified. Dashes denote union metrics absent from the archived report.

| Carrier | Key scope | Sign hits | Accepts | Alerts | Max raw | 95% UB |
| --- | --- | --- | --- | --- | --- | --- |
| spatial | 0 | 0 | 0 | 0 | 4270 | 0.1497% |
| spatial | 1 | 0 | 0 | 0 | 4243 | 0.1497% |
| spatial | 2 | 0 | 0 | 0 | 4234 | 0.1497% |
| spatial | 3 | 0 | 0 | 0 | 4264 | 0.1497% |
| spatial | 4 | 0 | 0 | 0 | 4233 | 0.1497% |
| spatial | 5-key union | 0 | -- | -- | 4270 | 0.1497% |
| dct | 0 | 0 | 0 | 0 | 4272 | 0.1497% |
| dct | 1 | 0 | 0 | 0 | 4241 | 0.1497% |
| dct | 2 | 0 | 0 | 0 | 4239 | 0.1497% |
| dct | 3 | 0 | 0 | 0 | 4229 | 0.1497% |
| dct | 4 | 0 | 0 | 0 | 4249 | 0.1497% |
| dct | 5-key union | 0 | -- | -- | 4272 | 0.1497% |
| Both | 5-key union | 0 | 0 | 0 | 4272 | 0.1497% |

## Table 4B. GS++-decoded-stream majority-vote diagnostic

The BA > 181/256 rule applies to the GS++-decoded stream. These rows describe that diagnostic on the same photos. The archived diagnostic supplies one-sided 95% bounds for the unions.

| Carrier | Key scope | Hits | Max matched bits | 95% UB |
| --- | --- | --- | --- | --- |
| spatial | 0 | 0 | 155 | -- |
| spatial | 1 | 0 | 154 | -- |
| spatial | 2 | 0 | 153 | -- |
| spatial | 3 | 0 | 153 | -- |
| spatial | 4 | 0 | 152 | -- |
| spatial | 5-key union | 0 | 155 | 0.1497% |
| dct | 0 | 0 | 162 | -- |
| dct | 1 | 0 | 157 | -- |
| dct | 2 | 0 | 156 | -- |
| dct | 3 | 0 | 149 | -- |
| dct | 4 | 0 | 155 | -- |
| dct | 5-key union | 0 | 162 | 0.1497% |
| Both | 5-key union | 0 | 162 | 0.1497% |
