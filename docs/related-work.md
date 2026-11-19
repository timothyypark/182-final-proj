# Related work and novelty check

**How this was made:** a literature search on 2026-11-19 (web search plus reading abstracts and parts of papers).

**Verification status:**
- Titles, authors and arXiv IDs were confirmed for Gibson et al. 2026 and Bratulić et al. 2025.
- The ICL scoring rules of Chan et al. 2022 and Singh et al. 2025 were confirmed from the papers.
- Other details come from the search and partial reads.
- Check each paper before citing a specific claim from it.

## Verdict on each of our claims

| Our claim | Verdict | Closest prior work |
|---|---|---|
| 1. Whether ICL emerges depends on the ratio attention LR / control LR. Lowering only the embedding/readout LR rescues ICL | **Our version appears new; the idea is partly known** | Gibson, Cui & Reddy 2026; Anand et al. 2025; Singh et al. 2023 |
| 2. IWL onset ~1 / control LR, nearly independent of attention LR; a race between ICL and IWL | **The race is already known.** The parameter-group decoupling of IWL timing appears new | Reddy 2024; Nguyen & Reddy 2025; Singh et al. 2025 |
| 3. Upper limit on attention LR: weight-norm blow-up slows both ICL and IWL, without loss spikes | **The mechanism is known in general; its effect on ICL appears new** | Wortsman et al. 2023; Zhai et al. 2023 |
| 4. ICL onset does not scale like 1/LR ("fast or never") | **Appears new.** No LR sweep of ICL onset was found | Nguyen & Reddy 2025; Gopalani & Hu 2025 |
| 5. IWL on held-out drawings (~0.36) vs training drawings (~0.93); CIWL saturates before real memorization | **Partly preempted** (held-out-exemplar IWL has been used). The gap and the CIWL critique appear new | Bratulić et al. 2025 |

**We found no paper that does either of the following:**
- sweep learning rate as the variable that decides ICL vs IWL;
- give attention and embedding/unembedding separate learning rates in an ICL setting.

## Closest papers

### Gibson, Cui & Reddy (2026): the main paper to position against
"Distinct mechanisms underlying in-context learning in transformers," arXiv:2604.12151.
- **Setting:** a 2-layer transformer on a mixture of Markov chains.
- **Claim:** the memorize/generalize boundary is set by kinetic competition between subcircuits.
- **What they did:** shifted the boundary causally, by reweighting the gradient on first-layer previous-token
  attention (slowing the ICL circuit), or by speeding memorization.
- **How we differ:** this is the mirror image of our rescue experiment. They use a targeted gradient intervention on a
  synthetic task; we use ordinary per-group optimizer LRs on the standard Omniglot task.
- **Caveat:** the intervention details come from a partial read of the full text. The abstract confirms only the
  "kinetic competition" claim.

### Anand, Lepori, Merullo & Pavlick (ICLR 2025)
"Dual Process Learning: Controlling Use of In-Context vs. In-Weights Strategies with Weight Forgetting,"
arXiv:2406.00053.
- **What they did:** reset the embedding matrix periodically ("active forgetting"), which keeps an in-context
  strategy alive.
- **Relation to ours:** the same intuition (handicap embedding learning to favour ICL), done with resets rather than an
  LR. They use one AdamW LR and no race framing.

### Singh et al. (NeurIPS 2023)
"The Transient Nature of Emergent In-Context Learning in Transformers," arXiv:2311.08360.
- **What they did:** applied weight decay selectively to the embedding layers, which stopped ICL from fading.
  Applying it only to attention did not.
- **Relation to ours:** the closest parameter-group result in the Omniglot paradigm. It concerns persistence through
  regularization, not emergence through LR.

### Fu et al. (2023): a contrast to discuss
"Breaking through the learning plateaus of in-context learning in Transformer," arXiv:2309.06054.
- **What they found:** a weak "weights component" goes with longer ICL plateaus, and strengthening it shortens them.
- **Relation to ours:** this is the opposite direction from our result. Discuss why.

## The race / competition account (already established)

- **Reddy (ICLR 2024),** "The mechanistic basis of data dependence and abrupt learning in an in-context classification
  task," arXiv:2312.03002. States the race explicitly: ICL is learned if IWL takes longer than ICL; once ICL is
  learned, IWL freezes. Single SGD LR.
- **Nguyen & Reddy (ICLR 2025),** "Differential learning kinetics govern the transition from memorization to
  generalization during in-context learning," arXiv:2412.00104.
  - Memorizing and generalizing subcircuits are largely independent.
  - The network must acquire ICL before it memorizes, or memorization removes the gradient ICL needs.
  - ICL onset scales with context length and depends exponentially on initialization.
  - Single LR.
- **Singh et al. (2025),** "Strategy Coopetition Explains the Emergence and Transience of In-Context Learning,"
  arXiv:2503.05631.
  - Same Omniglot 2-layer attention-only setup; introduces the CIWL eval.
  - Includes a toy model of racing plus "coopetition": ICL and CIWL share subcircuits and cooperate as well as
    compete.
  - **We should address this:** a pure race may not be the whole story.
- **Wurgaft, Lubana, Park, Tanaka, Reddy & Goodman (NeurIPS 2025),** "In-Context Learning Strategies Emerge
  Rationally," arXiv:2506.17859. A Bayesian account of strategy choice and transience.
- **Park, Lubana, Pres & Tanaka (ICLR 2025),** "Competition Dynamics Shape Algorithmic Phases of In-Context
  Learning," arXiv:2412.01003.

## Upper-edge mechanism (attention instability)

- **Wortsman et al. (2023),** "Small-scale proxies for large-scale Transformer training instabilities,"
  arXiv:2309.14322. Attention-logit growth at high LR in small models, fixed by qk-layernorm. Theirs shows up as loss
  divergence; ours shows up as slowed learning without spikes.
- **Zhai et al. (ICML 2023),** "Stabilizing Transformer Training by Preventing Attention Entropy Collapse,"
  arXiv:2303.06296. Attention entropy collapse goes with unstable training. Measuring attention entropy in our
  checkpoints would tie our weight-norm growth to this mechanism.

## Evaluation conventions (for the methods section)

- **Chan et al. (NeurIPS 2022),** "Data Distributional Properties Drive Emergent In-Context Learning in
  Transformers," arXiv:2205.05055.
  - 8 context pairs; bursty training (typically 90%) and Zipfian class frequencies.
  - ICL is tested on held-out classes, 2-way 4-shot, with labels re-assigned to 0/1. Accuracy counts only labels 0
    and 1 (chance ½).
  - IWL uses trained classes and is scored over all labels.
  - Their LR sweep was only for a transformer vs RNN comparison.
- **Singh et al. (2025):** 2 context pairs, 100% bursty, frozen ResNet18 features. ICL/CIWL/Flip accuracy is
  "restricted to the two labels present in context" (chance 0.5); IWL is scored over all classes.
- **Bratulić et al. (GCPR 2025),** "Unlocking In-Context Learning for Natural Datasets Beyond Language Modelling,"
  arXiv:2501.06256.
  - Reportedly splits Omniglot exemplars 18 / 2 and evaluates IWL on held-out samples of training classes.
  - As far as we saw, they don't report the gap against training-exemplar IWL.
  - (The abstract doesn't mention this; it comes from the agent's read of the text.)
- **Held-out-exemplar IWL elsewhere:** Reddy 2024, Nguyen & Reddy 2025 and Chan, Chen, György & Schuurmans (ICLR 2025,
  arXiv:2410.23042) use class prototypes plus fresh noise. Their IWL is effectively on new exemplars, but with small
  noise.

## Other papers to cite

- **Olsson et al. (2022),** "In-context Learning and Induction Heads," transformer-circuits.pub.
- **Singh et al. (2024),** "What needs to go right for an induction head?", arXiv:2404.07129.
- **Bietti et al. (NeurIPS 2023),** "Birth of a Transformer: A Memory Viewpoint," arXiv:2306.00802. Global bigrams are
  learned fast and the induction head slowly. Check whether their simplified model freezes embeddings before citing
  that detail.
- **Raventós et al. (NeurIPS 2023),** "Pretraining task diversity and the emergence of non-Bayesian in-context learning
  for regression," arXiv:2306.15063. They treat LR as a nuisance parameter (largest stable LR).
- **Gopalani & Hu (NeurIPS 2025),** "What Happens During the Loss Plateau? Understanding Abrupt Learning in
  Transformers," arXiv:2506.13688. Under SGD, a smaller LR gives longer plateaus.
- **Optional, for the per-group LR framing:** work on embedding-LR scaling, e.g. "Optimal Embedding Learning Rate in
  LLMs: The Effect of Vocabulary Size" (arXiv:2506.15025), and muP-style per-layer LRs. These connect our knob to
  standard practice. Only the abstracts were checked.

## A caveat to raise ourselves

The "ICL onset is fast or never" pattern (claim 4) could partly come from the race itself. Late ICL may never be
observed because IWL has already removed its gradient, not because the ICL circuit's speed is independent of LR.
