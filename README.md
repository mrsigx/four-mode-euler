# A circulation obstruction for a four-mode family of self-similar Euler profiles

[![Circulation Certificate Suite](https://github.com/mrsigx/four-mode-euler/actions/workflows/verify.yml/badge.svg)](https://github.com/mrsigx/four-mode-euler/actions/workflows/verify.yml)

**Brandon Hacker, Null Limit Co**  
Public release, November 29, 2026. Manuscript dated November 22, 2026.

[Read the paper (PDF)](paper.pdf) · [Download the TeX source and checker (ZIP)](paper-source.zip) · [Null Limit publication](https://nulllimit.co/publications/four-mode-euler/)

This is a research preprint. The automated checks reproduce the finite certificate and its controls; they are not an independent referee report on the full proof.

## Result

For a stationary three-dimensional incompressible Euler profile, the pressure gradient integrates to zero around any closed loop. At spatial similarity exponent 4/9, fourteen fixed square loops detect a nonzero momentum residual for every nonzero member of an explicit four-mode family. The obstruction persists on the cube [-1, 1]³ when a perturbation and its first derivative each have supremum norm at most M/100000, where M is the largest absolute base coefficient. The derivative uses the Frobenius norm. The perturbation may break the original symmetries. The paper also gives a sharp lower bound of 17|c₂|/3 on a quadratic vorticity residual coefficient for the unperturbed fields.

## Run the certificate

Use Python 3 and its standard library. From a clone of this repository or the extracted source archive, run

```sh
cd anc
python -I -B check_d2_four_mode_exclusion.py
python -I -B oracle.py
python -I -B test_checker_controls.py
```

The first command encloses all 196 entries of the circulation matrix with rational arithmetic and verifies a maximum row-sum norm below 280 for its inverse. The second independently checks one signed circulation by Stokes’ theorem. The third tests that the checker rejects deliberately corrupted inputs. [Checker documentation](anc/README.md)

[SHA-256 checksums](SHA256SUMS) identify the PDF and source archive in this release. The paper cites [Dylan Z. Liu’s related preprint](https://doi.org/10.5281/zenodo.23461703) for the whole-space comparison.

Under its stated hypotheses, Liu's theorem also implies the whole-space exclusion. This paper supplies an explicit cube-local perturbation radius and a sharp residual bound through its own estimates.

## Credits

Brandon Hacker personally funded this research for Null Limit Co and directed the testing and review. He used ChatGPT (OpenAI), Claude (Anthropic), and Gemini (Google) to help develop and check the mathematical arguments and code, and to prepare the manuscript.

For inquiries about funded follow-up work, [contact Null Limit](https://nulllimit.co/#consulting).

## License

- **Verification code (`anc/`, `.github/`):** Licensed under either [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT), at your option.
- **Manuscript (`paper.tex`, `paper.pdf`):** Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE-CC-BY-4.0).
