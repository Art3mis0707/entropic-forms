# Entropic Forms
**Information-Theoretic Audio Visualization, Raga Embedding, and Neural Audio Synthesis**

GSoC 2026 Project Proposal for HumanAI
Applicant: Gayatri, R.V. College of Engineering (CSE, graduating July 2026)
Demo: open `demo.html` locally, no server needed

---

## Table of Contents

1. [What This Project Is](#1-what-this-project-is)
2. [Why Indian Classical Music](#2-why-indian-classical-music)
3. [The Three Research Questions](#3-the-three-research-questions)
4. [Mathematical Foundations](#4-mathematical-foundations)
5. [The Forward Pipeline](#5-the-forward-pipeline)
6. [IFS and the Barnsley Fern](#6-ifs-and-the-barnsley-fern)
7. [Research Question 1: Does the Feature Space Capture Raga Structure](#7-research-question-1--does-the-feature-space-capture-raga-structure)
8. [Research Question 2: The Inverse Problem](#8-research-question-2--the-inverse-problem)
9. [Research Question 3: Fractal as Interface](#9-research-question-3--fractal-as-interface)
10. [Current Prototype](#10-current-prototype)
11. [Why IFS and Why Neurochaos](#11-why-ifs-and-why-neurochaos)
12. [Connection to HumanAI](#12-connection-to-humanai)
13. [Timeline](#13-timeline)
14. [About Me](#14-about-me)
15. [How to Run](#15-how-to-run)
16. [Test Audio Files](#16-test-audio-files)
17. [References](#17-references)

---

## 1. What This Project Is

Entropic Forms maps the information geometry of an audio signal to the structural parameters of a generative fractal. Three information-theoretic features are extracted from the audio, Shannon entropy, spectral flatness, and Higuchi fractal dimension, and mapped to the affine transform parameters of an Iterated Function System. A pure sine tone produces a tall symmetric fern. White noise produces a squat asymmetric bush. Each audio signal produces a shape that is specific to its information structure, not its loudness or pitch.

The working prototype already demonstrates this pipeline. You upload an audio file, watch each step of the computation, and see the fractal grow from your audio's information content.

But the prototype is just a starting point. The project has three research questions that require a full GSoC to investigate properly.

The first is whether this (H, SF, FD) feature space captures musically meaningful similarity, specifically within Indian classical music. Do ragas cluster in this space in ways that correspond to their structural and perceptual character?

The second is the inverse problem. Given a target point in (H, SF, FD) space, can a small neural network synthesize audio that lands there? Can you go from fractal to sound?

The third is closing the loop into an instrument. Can a performer draw on the fractal canvas and hear the raga character that corresponds to that shape?

---

## 2. Why Indian Classical Music

Indian classical music, both Hindustani and Carnatic, is an unusually good test case for information-theoretic analysis.

Each raga has a restricted note set (typically 5 to 7 notes from the 12-tone or 22-shruti system), characteristic ascending and descending phrases (aaroh and avaroh), characteristic ornaments (gamak, meend), a rasa or emotional quality (shringara, karuna, veer, and others), and in Hindustani music a prescribed time of performance that is believed to correspond to the raga's perceptual character.

This structure creates testable predictions. Ragas sharing a parent scale (thaat in Hindustani, melakarta in Carnatic) should cluster more tightly in information space than ragas from different parent scales. Ragas associated with similar rasa should be closer in (H, SF, FD) space than ragas with opposing rasa. Morning ragas (Bhairav, Todi) versus night ragas (Bhairavi, Yaman) should occupy different regions.

These are real empirical questions. If the (H, SF, FD) embedding captures them, it means information-theoretic features are tracking something meaningful about the perceptual and structural character of ragas. If it does not, that is equally informative and points toward what additional features are needed.

There is also a personal motivation. The 22-shruti system uses microtonal intervals that do not exist in standard Western equal temperament. The information-theoretic properties of microtonal structures, how they affect spectral spread and waveform complexity, have not been studied in this framework. This project is an opportunity to look at that empirically for the first time.

---

## 3. The Three Research Questions

**Q1: Does the (H, SF, FD) embedding capture raga structure?**

Build a corpus of raga recordings. Compute embeddings. Analyze clustering against raga families, rasa, time associations, and performer. Run a human similarity judgment study and compare human judgments to distances in the feature space. This is a contribution to computational musicology that stands on its own regardless of what comes next.

**Q2: Can a neural network invert the mapping?**

Implement differentiable feature extraction in PyTorch. Train a small network that takes a target (H, SF, FD) triple and outputs additive synthesis parameters (frequencies, amplitudes, noise floor, envelope shape) such that the synthesized audio achieves those features. The training loss is the L2 distance between target features and features computed from the synthesized output. Evaluate whether the synthesis is perceptually coherent and whether it sounds like it belongs to the raga region of feature space it was trained on.

**Q3: Fractal as interface**

Close the loop. A user draws on the fractal canvas or drags the fractal parameters. The system finds the closest raga audio in the corpus (retrieval) or synthesizes new audio using the inverse network. The fractal becomes a visual interface for navigating the information space of Indian classical music.

---

## 4. Mathematical Foundations

### Shannon Entropy (H)

Shannon entropy measures uncertainty in a probability distribution. Applied to audio, we treat the normalized power spectrum as a probability distribution over frequencies.

```
H = -sum( p_i * log2(p_i) )

p_i = |FFT(x)|^2_i / sum( |FFT(x)|^2_j )

H_norm = H / log2(N_bins)    # normalized to [0, 1]
```

A pure 440Hz sine tone gives H near 0.12. White noise gives H near 0.94. A typical raga alap (slow exploratory section) sits around 0.4 to 0.6 depending on the density of the melodic movement.

### Spectral Flatness (SF)

Spectral flatness is the ratio of the geometric mean to the arithmetic mean of the power spectrum. It is also called Wiener entropy.

```
SF = exp( (1/N) * sum( log|FFT(x)|^2_i ) )
     / ( (1/N) * sum( |FFT(x)|^2_i ) )
```

This must be computed in linear power domain. The common error is computing it on the Uint8Array from `getByteFrequencyData()`, which maps dB to 0-255 and makes SF return 1.0 for every signal. The correct implementation converts bytes back to linear power first:

```javascript
const db = (freqData[i] / 255.0) * 100.0 - 100.0;
const power = Math.pow(10, db / 10) + 1e-10;
```

SF distinguishes tonal from noise-like content in a way that H alone cannot. A raga with heavy gamak (rapid pitch oscillation) will have higher SF than the same raga played cleanly, even if the note set and thus spectral spread are similar.

### Higuchi Fractal Dimension (FD)

The Higuchi method estimates the fractal dimension of a time series from its length across timescales.

```
L(m, k) = [(N-1) / (floor((N-m)/k) * k^2)] * sum|x(m+i*k) - x(m+(i-1)*k)|

FD = slope of log(L(k)) against log(1/k)
```

FD ranges from 1 (smooth, line-like) to 2 (maximally irregular). It captures waveform self-similarity across timescales, which is structurally different from what H and SF measure. A sitar has characteristic attack transients that produce higher FD than a flute playing the same note, even if their spectral content is similar.

### The Feature Space

| Feature | Range | What it captures |
|---|---|---|
| Shannon H | 0 to 1 | Spectral spread |
| Spectral Flatness SF | 0 to 1 | Tonal vs noise-like quality |
| Higuchi FD | 1 to 2 | Waveform self-similarity across scales |

---

## 5. The Forward Pipeline

```
Audio input (file or mic)
        |
        v
  PCM decode, 2-second window
  44100 Hz, mono, normalized
        |
        v
  FFT via OfflineAudioContext
  Linear power domain
        |
      __|______________
     |                 |
     v                 v
  Shannon H       Time-domain samples
  from spectrum        |          |
     |                 v          v
     |             SF via     FD via
     |             Wiener     Higuchi
     |             entropy    method
     |                 |          |
     |_________________v__________|
                       |
                       v
               Parameter mapping
               H  -> branch angle
               SF -> compression scale
               FD -> frond density
                       |
                       v
               IFS attractor rendering
               2,000,000 iterations
                       |
                       v
                Fractal form
```

---

## 6. IFS and the Barnsley Fern

An Iterated Function System is a finite set of contraction mappings on a metric space. By the Banach fixed-point theorem, any contractive IFS has a unique compact invariant set called its attractor, which is the fractal.

The Barnsley fern uses four affine transformations:

```
T_i(x, y) = [a_i  b_i] [x]   [e_i]
             [c_i  d_i] [y] + [f_i]
```

The attractor is rendered via the chaos game: repeatedly apply a randomly chosen transform weighted by probability, plot each point after burn-in. Two million iterations gives a dense resolved image.

The audio features modulate the transform parameters directly:

```
angle  = H * 0.55                          # frond splay
sc     = 0.88 - SF * 0.38                  # main branch compression
ey     = 1.80 - SF * 0.90                  # height
fp     = 0.05 + (FD - 1) * 0.22           # frond density weight
twist  = H * 0.12                          # asymmetric tilt
tip_p  = max(0, (H + SF - 0.8) * 0.12)   # tip spray for complex audio only
```

The mapping is continuous: nearby points in (H, SF, FD) space produce nearby attractors. This is what makes the fractal a meaningful geometric rendering of the information space rather than an arbitrary visual.

---

## 7. Research Question 1 — Does the Feature Space Capture Raga Structure

### Corpus Construction

The target corpus is 1,000 to 1,500 clips, roughly 30 seconds each, from recordings of Hindustani and Carnatic ragas. Sources include the Dunya dataset, the Saraga corpus (CompMusic project, Universitat Pompeu Fabra), and YouTube recordings of established artists where licensing permits.

Metadata per clip: raga name, thaat or melakarta parent scale, rasa classification, time association (morning, afternoon, evening, night, seasonal), instrument, performer, tradition (Hindustani or Carnatic).

Each clip gets a (H, SF, FD) triple computed over multiple 2-second windows (with averaging and variance). This gives a distribution per clip rather than a single point, which is more robust for clustering.

### Analysis Plan

**Clustering analysis.** K-means and hierarchical clustering in (H, SF, FD) space. Do natural clusters correspond to thaat/melakarta families? Adjusted Rand Index against ground-truth raga labels.

**Rasa analysis.** Do the nine rasa categories occupy distinguishable regions of feature space? ANOVA across rasa groups on each feature dimension. Pairwise distances between rasa centroids.

**Time association.** Hindustani ragas are assigned to specific times. Morning ragas (Bhairav, Bhairavi, Todi) versus afternoon ragas (Bhimpalasi, Multani) versus night ragas (Yaman, Darbari). If time associations reflect perceptual character, they should correspond to feature space regions.

**Instrument and performer control.** Partial correlation to separate the contribution of raga identity from instrument timbre and performer style. The same raga on sitar versus flute versus sarangi will have different absolute (H, SF, FD) values. The question is whether raga identity is recoverable after controlling for instrument.

**Human similarity study.** 30-participant listening study using a triplet paradigm: given three clips A, B, C, is A more similar to B or to C? Compare human judgments to distances in (H, SF, FD) space versus MFCC space. This gives a behavioral ground truth for what similarity means in this music.

### Expected Contributions

A labeled raga corpus with (H, SF, FD) embeddings, publicly released. A study of whether information-theoretic features capture raga structure, with implications for computational ethnomusicology. A comparison of hand-crafted information features versus learned MFCC embeddings on a cross-cultural music similarity task.

---

## 8. Research Question 2 — The Inverse Problem

### Problem Statement

Given a target point (H*, SF*, FD*) in feature space, synthesize audio x such that H(x) = H*, SF(x) = SF*, FD(x) = FD*.

This is a non-trivial inverse problem. The forward map (audio to features) is many-to-one: infinitely many audio signals achieve any given (H, SF, FD) triple. The goal is not to recover a specific audio signal but to synthesize one that is perceptually coherent and sounds like it belongs to the region of raga space nearest to the target point.

### Architecture

**Differentiable feature extraction.** Implement H, SF, and FD in PyTorch so that gradients flow through the feature computation back to the synthesis parameters. This is the key technical contribution: differentiable Higuchi FD is non-trivial and has not been implemented in this context before.

**Synthesis model.** Additive synthesis with learnable parameters: a set of sinusoidal components with frequencies, amplitudes, and phase envelopes, plus a noise floor with spectral shape control. The synthesis model is fully differentiable.

```
x(t) = sum_k A_k(t) * sin(2*pi*f_k*t + phi_k) + sigma(t) * noise(t)
```

Parameters: frequencies f_k, amplitude envelopes A_k(t), noise envelope sigma(t), noise spectral shape.

**Network.** A small MLP (3 to 4 layers, 256 hidden units) maps (H*, SF*, FD*) to synthesis parameters. Input is the 3-dimensional feature target. Output is the synthesis parameter vector (around 50 to 100 dimensions depending on the number of partials).

**Training.** The network is trained end-to-end. The loss is the L2 distance between target features and features computed from the synthesized audio:

```
L = ||H(synth(net(H*, SF*, FD*))) - H*||^2
  + ||SF(synth(net(H*, SF*, FD*))) - SF*||^2
  + ||FD(synth(net(H*, SF*, FD*))) - FD*||^2
  + lambda * perceptual_loss
```

The perceptual loss term penalizes synthesis that achieves target features via unnatural means (e.g., broadband noise that happens to hit a target FD value but sounds nothing like music).

**Raga conditioning.** After the basic network is trained, add a conditioning input: the nearest raga centroid from the corpus. This steers synthesis toward sounds that are perceptually consistent with the raga region of feature space, rather than arbitrary audio that achieves the target features.

### Evaluation

Feature reconstruction accuracy: how close does the synthesized audio land to the target (H*, SF*, FD*) point?

Perceptual coherence: informal listening evaluation and potentially a small study asking whether synthesized clips sound like they belong to Indian classical music.

Raga conditioning quality: does conditioning on a raga centroid produce output that is more raga-like than unconditioned synthesis targeting the same point?

---

## 9. Research Question 3 — Fractal as Interface

This brings everything together into an instrument.

The fractal canvas becomes interactive. A user can drag a point on the Barnsley fern (pulling fronds, compressing the stem, adjusting density) and the underlying (H, SF, FD) values update in real time. The system then either retrieves the nearest raga clip from the corpus or runs the inverse network to synthesize new audio.

In retrieval mode, the fractal is a visual interface for browsing the raga corpus. Shapes that look similar correspond to ragas that are informationally similar.

In synthesis mode, the fractal is a compositional tool. Drawing a specific shape generates audio with that specific information structure, constrained to sound like it belongs to the raga space the network was trained on.

This closes a loop that connects three things: information theory (the feature space), fractal geometry (the visual representation), and Indian classical music (the semantic domain). The fractal is not decorative. It is a geometric map of a musical information space, and it is navigable.

---

## 10. Current Prototype

The working prototype in `demo.html` demonstrates the full forward pipeline step by step.

Step 1 accepts any audio file.
Step 2 decodes to PCM and draws the waveform for a 2-second window from the signal midpoint.
Step 3 computes H, SF, and FD with animated bars and exact values for your file.
Step 4 shows the mapping formulas with computed parameter values substituted in.
Step 5 renders the IFS fractal at 2,000,000 iterations in chunks of 80,000 per animation frame.

The whole thing is a single HTML file with no dependencies. It works on Safari and Chrome directly from the filesystem. Feature extraction uses OfflineAudioContext. IFS rendering uses ImageData direct pixel writes rather than canvas drawing primitives.

Verified feature values on the included test files:

| File | H | SF | FD | Shape |
|---|---|---|---|---|
| audio_sine.wav | 0.117 | 0.002 | 1.005 | Tall, upright, symmetric |
| audio_chord.wav | 0.330 | 0.000 | 1.011 | Wider, still structured |
| audio_noise.wav | 0.935 | 0.587 | 2.000 | Dense, bushy, gold-tinted |
| audio_rhythm.wav | 1.000 | 1.000 | 1.973 | Squat, splayed, asymmetric |

---

## 11. Connection to HumanAI

This project contributes to HumanAI's mission at several levels.

For computational musicology, the raga corpus study produces a publicly released dataset with information-theoretic embeddings and a methodology that can be applied to other non-Western musical traditions. The comparison between hand-crafted information features and learned embeddings on a cross-cultural similarity task is a direct methodological contribution.

For the digital humanities broadly, the project develops a framework for rendering the information structure of sound as a navigable visual form. This is applicable beyond music to speech, environmental recording, historical audio archives, and any domain where understanding the information density of a recording matters.

For machine learning in the arts, the neural inverse problem, learning to synthesize audio that achieves target information-theoretic properties while sounding musically coherent, is a novel problem formulation. The differentiable Higuchi FD implementation in PyTorch is a reusable technical contribution for anyone working on information-theoretic audio synthesis.

For artists and performers, the fractal interface closes the loop into something usable as an instrument. The system is open-source and designed to be extended with new fractal families, new feature extractors, and new musical domains.

---

## 12. Timeline

**Community Bonding Period (May 1 to 24)**

Read through the Saraga and Dunya dataset documentation. Set up the corpus collection pipeline. Implement H, SF, and FD in Python (numpy and scipy) and validate against the browser implementation on the same audio files. Discuss with mentors which raga families and traditions to prioritize given data availability.

**Weeks 1 to 2: Corpus Collection and Feature Extraction**

Collect 1,000 to 1,500 raga clips from Saraga, Dunya, and additional sources. Clean and normalize audio. Compute (H, SF, FD) embeddings with windowed averaging. Build metadata table with raga name, thaat/melakarta, rasa, time association, instrument, performer.

**Weeks 3 to 4: Corpus Analysis**

Clustering analysis (K-means, hierarchical). Rasa and time association analysis. Instrument and performer control via partial correlation. Write up findings as a short report that will become a section of the final documentation.

**Week 5: Human Similarity Study**

Design and run triplet study with 30 participants (can be done via an online form). Analyze human judgments versus (H, SF, FD) distances versus MFCC distances.

**Weeks 6 to 7: Differentiable Feature Extraction**

Implement H, SF, and FD as differentiable PyTorch operations. Validate gradients numerically. This is the technical core of the inverse problem and the step I expect to take the most iteration.

**Weeks 8 to 9: Inverse Network**

Build and train the MLP. Start without raga conditioning (pure feature reconstruction). Add raga conditioning once the basic network converges. Evaluate feature reconstruction accuracy and run informal perceptual evaluation.

**Week 10: Fractal Interface**

Make the fractal canvas interactive in the browser. Dragging fractal parameters updates (H, SF, FD) in real time. Connect to corpus retrieval (nearest neighbor in feature space). Connect to the synthesis network via a small Flask API.

**Weeks 11 to 12: Evaluation, Documentation, Release**

Full evaluation of all three research questions. Write up findings. Release corpus embeddings, code, and trained model weights. Record a walkthrough video demonstrating the full pipeline from raga recording to fractal to synthesized audio.

---

## 13. How to Run

No build step and no server required for the forward pipeline demo.

```bash
git clone https://github.com/YOUR_USERNAME/entropic-forms
cd entropic-forms

# Open directly, file upload works on both Safari and Chrome
open demo.html

# Or serve locally, required for mic mode on Safari
python3 -m http.server 8080
# open http://localhost:8080/demo.html
```

The Python corpus pipeline requires:

```bash
pip install librosa numpy scipy matplotlib torch
```

---

## 14. Test Audio Files

| File | Description | H | SF | FD |
|---|---|---|---|---|
| audio_sine.wav | Pure 440Hz sine tone | 0.117 | 0.002 | 1.005 |
| audio_chord.wav | Harmonic series chord, 8 partials | 0.330 | 0.000 | 1.011 |
| audio_noise.wav | White noise | 0.935 | 0.587 | 2.000 |
| audio_rhythm.wav | Amplitude-modulated noise at 4Hz | 1.000 | 1.000 | 1.973 |

Start with audio_sine.wav and audio_noise.wav. The contrast is the clearest demonstration of what the pipeline does. A tall symmetric fern versus a dense asymmetric bush, same code, same pipeline, different information structure.

---

## 15. References

1. Barnsley, M.F. (1988). Fractals Everywhere. Academic Press.
2. Nagaraj, N., Balasubramanian, K., and Dey, S. (2013). A New Complexity Measure for Time Series Analysis and Classification. The European Physical Journal Special Topics, 222.
3. Shannon, C.E. (1948). A Mathematical Theory of Communication. Bell System Technical Journal, 27.
4. Higuchi, T. (1988). Approach to an Irregular Time Series on the Basis of the Fractal Theory. Physica D, 31.
5. Serra, X. et al. (2014). Creating a Research Corpus with the Dunya System. Proceedings of the AES International Conference.
6. Srinivasamurthy, A. et al. (2021). Saraga: Open Datasets for Research on Indian Art Music. Proceedings of ISMIR.
7. Nagaraj, N. et al. (2021). NeuroChaos Learning. arXiv preprint.
8. Falconer, K. (2003). Fractal Geometry: Mathematical Foundations and Applications. Wiley.
9. Lerdahl, F. and Jackendoff, R. (1983). A Generative Theory of Tonal Music. MIT Press.
10. Levy, M. and Sandler, M. (2008). Music Information Retrieval Using Social Tags and Audio. IEEE Transactions on Multimedia.

---

Submitted to HumanAI / GSoC 2026
Contact: human-ai@cern.ch, subject "Project Proposal: Entropic Forms"