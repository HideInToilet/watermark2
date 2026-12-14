# What the two-state verifier can measure

## Geometry of a decoded template

Within one DCT band let \(x\) be the normalized VAE latent of the query, \(y\) its normalized DDIM endpoint and \(k\) the unit template reconstructed from the blind verifier's output. Define \(a=x^\top k\), \(b=x^\top y\) and \(c=y^\top k\). For nonzero projected vectors,

\[
r=\frac{a-bc}{\sqrt{(1-b^2)(1-c^2)}}=
\frac{(P_y x)^\top P_y k}{\lVert P_y x\rVert\,\lVert P_y k\rVert},
\qquad P_y=I-yy^\top .
\]

The identity follows from \(P_y^2=P_y\). This is an uncentered partial cosine. The implementation floors the squared denominator at \(10^{-12}\). Only the first and last states are needed. DCT analysis is applied to both carrier types after reconstructing the template in the proper carrier coordinates.

**Endpoint information can be insufficient.** Fix a unit vector \(u\) orthogonal to \(y\) and write \(k=cy+\sqrt{1-c^2}u\). Set \(x_\pm=by\pm\sqrt{1-b^2}u\). The two triples have the same \(b,c\) and yield \(r=+1,-1\). This geometric example establishes that \(r\) is not determined by the two endpoint cosines. It says nothing about how often such examples arise in diffusion.

## A diagnostic model for a negative residual

Let \(x,k,n\) be orthonormal and let \(y=(\alpha x+\beta k+\sigma n)/L\), with \(L^2=\alpha^2+\beta^2+\sigma^2\) and positive \(\alpha,\beta\). Then \(a=0\), \(b=\alpha/L\), \(c=\beta/L\) and

\[
r=-\frac{\alpha\beta}{\sqrt{(\beta^2+\sigma^2)(\alpha^2+\sigma^2)}}.
\]

An endpoint that mixes otherwise independent content and template components can produce a negative residual purely from projecting both components off that mixture. As a contrasting case, if the two unit residual directions are independent and uniform on the sphere in the \(d-1\) dimensional complement of \(y\), symmetry gives \(E[r]=0\) and \(E[r^2]=1/(d-1)\). These are conditional geometric models. Real decoded templates depend on the endpoint, inversions are nonlinear and DCT coordinates are dependent. A negative residual alone cannot certify forgery. A high cosine alone cannot certify origin.

## What the archive tests

The blind reconstruction uses noisy decoded information. It omits unobserved PRC flips and includes the decoded magnitude payload. The pre-existing verifier has already selected rows with detectable signs and decodable messages. Keep these failures in unconditional denominators. Conditioning plots on eligibility is useful for mechanism diagnosis, with every such plot labeled.

[Lee et al.](https://arxiv.org/html/2606.29807v1) analyze angular and local geometric distortions of watermarked latents. A cosine to a recovered reference needs strong controls. This study compares a terminal mean, a learned spectrum of terminal alignments, the two-state profile, an unkeyed trajectory and a multi-state profile. The terminal mean over bands is a proxy control. It does not reproduce their full method. [Tripwire-WM](https://arxiv.org/html/2611.25226v1) already uses a reference check and semantic commitment. Our transfer question is whether a rule fitted on a different carrier improves the same accepting verifier without extra denoiser evaluations.

For any fixed eligibility rule and any fixed base verifier \(B\), define \(A=B\land\{w^\top f\ge t\}\). Then \(A\le B\) pointwise. At the same input, newly accepted forgeries are impossible. The cost is the number of genuine decisions that flip from accepted to rejected. Report this cost even when the original verifier already has a large false-rejection rate. No additional denoiser evaluation does not imply zero latency. The extra codec, transforms and reductions need a timing measurement.

## Falsification criteria

- A matched terminal-only verifier with equally low forgery acceptance and the same utility weakens the case for using the initial state.
- A matched unkeyed verifier with the same performance weakens the case for decoded template information.
- Poor performance on independently generated siblings or a different model limits any claim to archive-specific discrimination.
- A veto cannot recover genuine images rejected by the base verifier. Improving the base verifier's benign edit performance is a separate problem.
- The new score uses the same attack family during development and confirmation. Independent prompts and keys test transfer within that family. They do not establish resistance to an adaptive attacker or an unseen forgery family.
