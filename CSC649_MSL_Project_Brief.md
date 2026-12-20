# CSC649 Project Brief: Signer-Independent BIM Medical Sign Recognition

Compiled on 21 December 2026 for group 5C-05. This brief puts everything about our CSC649 project in one place: every requirement and comment from our lecturer, the dataset facts, the plan after his review, related work, and open questions. It is written so that an AI assistant or a teammate with no other context can use it.

**How to use it:** to start building, read the Quick summary, Part C (dataset) and Part E (methodology and build order). To review the plan, read Parts A, D, F and H.

**Contents**
- Quick summary
- Part A. Everything the lecturer has said
- Part B. Project definition
- Part C. Dataset
- Part D. The plan before and after the review
- Part E. Revised methodology and build plan
- Part F. Existing work, SOTA and what makes us different
- Part G. Risks, deliverables, report format and timeline
- Part H. Open questions
- Part I. References
- Appendix. The proposal as submitted

---

## Quick summary

| Item | Details |
|---|---|
| Course | CSC649 Special Topics in Computer Science. Bachelor of Computer Science (Hons.), Faculty of Computer and Mathematical Sciences, UiTM Perak Branch, Tapah Campus |
| Lecturer | Dr Zaaba Ahmad |
| Group | 5C-05: Aiman Haziq Bin Badrul Hissam, Muhammad Raziq Bin Abd Razak, Mohamed Syahmi Mikhael Bin Mohamed Kamal |
| Project | Recognise isolated Malaysian Sign Language (Bahasa Isyarat Malaysia, BIM) medical signs from video using MediaPipe keypoints, and test on signers the model has never seen |
| Dataset | MSL Medical (Kaggle, 2023, CC0): 7 signers, 40 word-level medical signs, 835 videos |
| Status | Proposal (15%) submitted and reviewed in Week 8 with the verdict "scale down". No resubmission needed. Next: build the system and write the final report |
| Core plan | Keypoint BiLSTM (baseline) vs keypoint Transformer (proposed), leave-one-signer-out testing with a separate validation signer, macro F1 for each held-out signer, ablation and efficiency experiments, and a small Flask demo built last. The raw-video CNN–LSTM is optional stretch work |

Naming: the dataset calls the language MSL (Malaysian Sign Language). The lecturer's review uses BIM (Bahasa Isyarat Malaysia). They are the same language.

---

## Part A. Everything the lecturer has said

Written material is copied word for word. Spoken instructions are given as the team reported them.

### A1. Proposal guidelines ("CSC649 Project Proposal Guidelines", October 2026), full text

```text
CSC649 Project Proposal Guidelines

1. General Instructions
- Submission Deadline: Week 9 (By Sunday)
- Format: Maximum of 3 pages, adhering to the provided evaluation criteria.
- Marks Allocation: 15% of the overall marks.
- Ensure clarity, conciseness, and adherence to academic writing standards.

2. Proposal Structure
Your proposal must include the following sections:

2.1 Project Title (3 Marks)
- Provide a clear and specific title reflecting the project's main focus.

2.2 Introduction (5 Marks)
- Briefly describe the context and background of the project.
- Highlight the importance of the chosen topic and its relevance to current advancements in computer science.

2.3 Problem Statement & Objectives (5 Marks)
- Clearly articulate the problem being addressed.
- Define specific, measurable objectives for the project.

2.4 Project Scope & Significance (5 Marks)
- Outline the scope of the project, including its boundaries and limitations.
- Explain the potential impact or contribution of the project.

2.5 Proposed Methodology (7 Marks)
- Detail the methods, models, or frameworks to be employed.
- Include information on:
  - Data source and dataset selection (must be from 2019 onward).
  - Key machine learning, deep learning, or image processing/computer vision techniques.
  - Chatbot design if applicable, including integration with a web-based UI.

2.6 Performance Metrics (5 Marks)
- Specify the metrics to be used for evaluating the project's performance (e.g., accuracy, F1-score, precision, recall, ROC/AUC).

3. Guidelines by Topic
Select one of the following topics and tailor your proposal accordingly:

3.1 Machine Learning (ML)
- Select a dataset relevant to the task (e.g., classification, regression, or clustering).
- Justify the choice of dataset and ML task.

3.2 Image Processing, Computer Vision, or Object Detection
- Use a suitable dataset for tasks like image classification, segmentation, or object detection.
- Mention preprocessing and algorithms (e.g., CNN, YOLO).

3.3 Chatbot Development
- Build a chatbot with advanced features, such as customization for a specific domain.
- Include a simple web UI interface using tools like HTML, CSS, and Flask.

3.4 Deep Learning (DL)
- Select a dataset for tasks like sequence prediction, sentiment analysis, or advanced vision tasks.
- Specify architecture (e.g., CNNs, RNNs) and pre-trained models if applicabl[e]

4. Assessment and Deduction Criteria
- Deduction of marks for late submission or failure to meet milestones (e.g., data selection and cleansing by Week 9).
- Refer to the evaluation rubric for detailed criteria.
```

Our project falls under 3.2 (computer vision) and 3.4 (deep learning). The review sheet labels it "Computer vision and sequence deep learning".

### A2. Rules for choosing the dataset and method (spoken, as reported by the team)

- Groups may use their own final year project (FYP) if it fits the topic guidance. Our three FYPs did not fit well, so we chose a Kaggle dataset.
- Otherwise, pick a Kaggle dataset that is **no older than 5 years**, and use **a method that people have not already used on that dataset**.
- His example: on the Stroke Prediction Dataset, we cannot use any of the methods people have already used. We must do something else, so that the work has novelty.
- The written guidelines say "from 2019 onward". His spoken rule (no older than 5 years) is stricter, so we follow it. MSL Medical (2023) meets both.
- Two sources were shared alongside these instructions:
  - arXiv cs.AI new submissions: https://arxiv.org/list/cs.AI/new
  - List of MyCite-indexed Malaysian journals: https://jpt.mohe.gov.my/images/MyCite_2025_RASMI.pdf

### A3. The lecturer's answer about novelty (WhatsApp voice note, 27 November 2026)

The team's question (Malay):

> haritu sir ada kata, kalau boleh dataset yg kami pilih tak boleh sama method dgn org yg pilih dataset tu, maksudnya macam mana ye sir?

English: "The other day you said the dataset we choose shouldn't use the same method as other people who chose that dataset. What does that mean, sir?"

His answer, as transcribed by the team (Malay, word for word):

> Ha, maksudnya kalau sama method, apa yang awak nak... uh... sumbangkan? Ha, macam tu. So, mestilah awak buat method yang orang tak pernah try. Katalah ada 10 method, satu sampai 10 method orang dah buat. Mungkin ada method terbaru, method yang ke-11. Ataupun... uh... ada tiga method yang orang dah try—method A, method B, method C. So, method D dengan E tak ada orang try lagi, algorithm tu tak ada orang try lagi. Ataupun awak gabungkan algorithm, ataupun method, approach awak berbeza, cara awak prepare data tu berbeza contohnya. Awak ada buat data augmentation, ataupun mungkin data tu awak gabungkan—multimodality. Ada ambil data gambar, ada juga ambil data sound, ataupun data nombor, gabungkan data ataupun jadikan dia novel—novelty. Jadi kalau awak... uh... tanya dekat ChatGPT ataupun Gemini ke apa, ha... awak bagi data tu, lepas tu awak... uh... bagi tahu dekat ChatGPT, "Okey, data set ni apa objektif dia, method dia ada A, B, C dah orang buat, cadangkan method apa yang boleh di-try lagi?" contohnya, ataupun teknik hybrid dan sebagainya.

English translation:

> It means: if you use the same method, what are you contributing? So you must use a method that people have never tried. Say there are 10 methods, and people have already done methods 1 to 10. Maybe there is a newer method, an 11th one. Or people have tried three methods, A, B and C, so methods D and E, algorithms nobody has tried yet. Or you combine algorithms or methods, your approach is different, the way you prepare the data is different, for example you use data augmentation, or maybe you combine data (multimodality): take image data, sound data or numeric data, combine the data, make it novel (novelty). So you could ask ChatGPT or Gemini: give it the dataset and say, "OK, this dataset's objective is this, people have already done methods A, B and C, suggest what other methods could be tried", or hybrid techniques and so on.

The ways to get novelty he gave:
1. A newer method, or an algorithm nobody has tried on the dataset.
2. A hybrid, or a combination of algorithms or methods.
3. A different way of preparing the data, such as data augmentation.
4. Combining types of data (multimodality: images, sound, numbers).

He also suggested asking ChatGPT or Gemini which untried methods or hybrid techniques could be used, after listing what has already been done on the dataset.

### A4. The lecturer's review of our proposal (Week 8), full text

```text
CSC649 / CLASS 5C
Signer Independent BIM Medical Sign Recognition
Computer vision and sequence deep learning, Week 8

Scope recommendation: Scale down
The unseen-signer evaluation is the strongest part of this proposal. Seven signers and 40 signs give
a valuable benchmark, but the raw-video CNN–LSTM, keypoint models and interface raise the
workload.

What to revise
01 Keep the keypoint LSTM and keypoint Transformer. Begin with a subset of signs that has
adequate coverage across signer IDs, and expand only after the grouped experiment works.
Treat raw-video comparison and Flask as stretch work.
02 Use leave-one-signer-out testing with separate training-signer validation. Report class counts
for each fold and define how to handle missing keypoints and absent classes. Apply
augmentation to training clips only.
03 Report macro F1 per held-out signer, the mean and spread across signers, and confusion
examples for similar signs. Describe the result as isolated-sign recognition for a dataset
benchmark.

Proposal format
Your submitted PDF is 5 pages. Fit the six required sections within three pages. Use a compact title
block and keep the evidence needed to explain the data, methods and metrics.

CSC649 Proposal Review / 5C-05
```

Team note: we do not need to resubmit the proposal. The scope and method changes apply to the project and the final report.

### A5. Group project guidelines (sent to the class), full text

```text
📢 CSC649 – GROUP PROJECT GUIDELINES

Assalamualaikum and greetings everyone.

All groups are required to follow the guidelines below in developing, evaluating and documenting their CSC649 projects.

The project should demonstrate technical competency, creativity, uniqueness, critical thinking and a good understanding of current and emerging technologies.

1. PROJECT TITLE & BACKGROUND
* Project title
* Problem background
* Problem statement
* Project objectives
* Target users and beneficiaries
* Project significance

2. EXISTING SOLUTIONS & SOTA ANALYSIS
* Review existing research, applications or commercial products.
* Identify relevant State-of-the-Art (SOTA) approaches.
* Compare existing solutions.
* Identify limitations and opportunities for improvement.
* Explain what makes your proposed solution different.

3. PROPOSED METHODOLOGY
* Dataset and data sources
* Data preprocessing
* Proposed techniques, models or algorithms
* System architecture and workflow
* Development tools and technologies
* Justification for the selected approaches

4. EXPERIMENTAL DESIGN
Students are encouraged to conduct meaningful experiments, such as:
* Baseline model vs proposed model
* Comparison of different models or algorithms
* Comparison with relevant SOTA approaches
* Different configurations or parameters
* Performance and computational efficiency analysis
* Ablation study, where applicable

Do not simply select a model, train it and report its accuracy. Demonstrate your thought process throughout the experimentation.

5. RESULTS & DISCUSSION
* Present results using appropriate tables, graphs and visualisations.
* Use suitable evaluation metrics.
* Analyse and explain the findings.
* Discuss why certain approaches perform better or worse.
* Identify weaknesses, limitations and possible improvements.

Negative experimental results are acceptable, provided that they are supported by proper analysis and justification.

6. SYSTEM DEVELOPMENT
Develop a functional prototype or proof of concept demonstrating the practical application of your proposed solution.

The system should demonstrate:
* Functionality
* Usability
* Technical implementation
* Practical relevance
* Integration of the proposed technology

7. CONCLUSION
* Summary of findings
* Achievement of objectives
* Project contributions
* Limitations
* Future improvements

8. PROJECT DELIVERABLES
* Project report
* Source code and GitHub repository
* Dataset or dataset references
* Experimental results
* Functional prototype
* Presentation slides
* System demonstration

━━━━━━━━━━━━━━━

🎯 WHAT MAKES AN A-GRADE PROJECT?

An excellent project should demonstrate:

✅ Uniqueness and creativity
✅ Quality of technical implementation
✅ Understanding of current SOTA technologies
✅ Meaningful comparative experiments
✅ Critical thinking and analytical skills
✅ Clear justification of technical decisions
✅ Comparison with existing research or market solutions
✅ Practical relevance and potential impact
✅ Quality of documentation and presentation

A sophisticated-looking system does not necessarily guarantee a high grade. Similarly, achieving high accuracy alone does not demonstrate an excellent project.

I am more interested in understanding:
* Why did you choose that approach?
* What alternatives did you consider?
* What experiments did you conduct?
* What did you discover?
* How is your solution different?
* What evidence supports your claims?

Your project should reflect your understanding, intellectual effort and problem-solving capabilities.
```

### A6. Feedback after the consultation sessions (Classes 5B and 5C), full text

```text
Assalamualaikum everyone, Classes 5B and 5C.

Following today's consultation sessions, I would like to highlight several common weaknesses that I noticed across the groups.

* System Development: Some groups fail to compare their proposed systems with existing systems or solutions available in the market. You need to identify their limitations and explain how your proposed system offers something different or better.
* Algorithm and Model Development: Some groups fail to explore and incorporate relevant State-of-the-Art (SOTA) approaches. Please conduct further research into recent technologies, models and methodologies relevant to your project.
* Uniqueness: You must clearly demonstrate what differentiates your project from existing solutions.
* Technical Justification: Every decision regarding your methodology, architecture, algorithm or technology should be supported by proper reasoning.

Remember, to achieve an A grade, simply developing a functional system or implementing an AI model is not enough.

You need to demonstrate uniqueness, quality, critical thinking and intellectual effort.

I want to see your thought process. Why did you choose that particular approach? What alternatives did you consider? What are the existing limitations? How does your proposed solution address them?

I am not expecting you to reinvent the wheel, but I expect you to demonstrate that you have put considerable thought and research into developing your project.

A working system demonstrates your ability to develop. A well-researched, well-designed and well-justified system demonstrates your ability to think as a computer scientist.

Please take today's feedback seriously and improve your respective projects accordingly.

Thank you.
```

### A7. Other material shared with the assignment

- **"How to review" slides.** A guide to peer-reviewing journal papers by Cezmi Akdis, Editor-in-Chief of the journal *Allergy*. The checks it lists, summarised:
  - Is the topic relevant, timely, significant and unique?
  - Is there a clear aim, stated early and investigated with suitable methods?
  - Are the methods described well enough to reproduce, suited to the problem and up to date?
  - Are there enough samples or experiments to draw conclusions?
  - Are the statistics correct and clearly presented?
  - Are the tables and figures accurate, consistent with the text and clearly labelled?
  - Does the discussion stay focused, compare with current knowledge and cover limitations and biases?
  - Has the work been checked for novelty against similar published work?
  - Do the title and abstract match the content?
- **Example paper.** "A Systematic Review of Retrieval-Augmented Generation Techniques for Mitigating Hallucinations in Chatbot Systems", an AiDAS 2026 conference paper by UiTM Tapah students with Zaaba Ahmad as corresponding author. It is probably a model for the structure and style of a write-up.

### A8. Checklist: every requirement and how we meet it

| Requirement | Source | How we meet it, or status |
|---|---|---|
| Topic fits computer vision or deep learning | A1 section 3 | Sequence deep learning on video keypoints |
| Dataset from 2019 onward and no older than 5 years | A1, A2 | MSL Medical, 2023 |
| A method nobody has used on this dataset | A2, A3 | Kaggle has one public notebook on it, and it trains no model. We found no published results. Our models and signer-independent testing are new for this dataset |
| Novelty route: new or untried method | A3 | A pose Transformer (SPOTER-style) on BIM signs. We found none applied to isolated BIM signs |
| Novelty route: different data preparation | A3 | Shoulder normalisation, explicit handling of missing hands, training-only augmentation without mirroring |
| Novelty route: hybrid or multimodal | A3 | Not used in the core plan. A keypoint plus raw-video combination could be stretch work |
| Data selection and cleansing by Week 9 | A1 section 4 | Dataset chosen. Cleaning (file parsing, coverage table, keypoint extraction) is the first build step |
| Scale down: keep keypoint LSTM and Transformer; start with a well-covered subset of signs | A4 point 01 | Planned (Parts D and E) |
| Raw-video comparison and Flask are stretch work | A4 point 01 | CNN–LSTM optional. Flask kept small and built last, because A5 lists a prototype and demo as deliverables |
| Leave-one-signer-out with a separate validation signer; class counts per fold; missing keypoints; absent classes; augment training clips only | A4 point 02 | Planned (Part E3, E1, E10) |
| Macro F1 per held-out signer, mean and spread, confusion examples; describe as an isolated-sign benchmark | A4 point 03 | Planned (Part E4) |
| Title and background, problem statement, objectives, target users, significance | A5 section 1 | Part B |
| Existing solutions and SOTA analysis, comparison, limitations, how we differ | A5 section 2, A6 | Part F. A market and app comparison is still to be researched |
| Methodology with architecture, workflow, tools and justification | A5 section 3, A6 | Part E, with reasons in E9 |
| Experiments: baseline vs proposed, model comparison, SOTA comparison, configurations, efficiency, ablation | A5 section 4 | Part E5 |
| Results and discussion, negative results allowed with analysis | A5 section 5 | Final report |
| Functional prototype or proof of concept | A5 section 6 | Flask upload demo (Part E6) |
| Conclusion | A5 section 7 | Final report |
| Deliverables: report, code and GitHub, dataset references, results, prototype, slides, demo | A5 section 8 | Part G |
| Answer: why this approach, alternatives, experiments, discoveries, difference, evidence | A5, A6 | Draft answers in Part F5 |

---

## Part B. Project definition

### B1. Title
- Proposal title: *Signer-Independent Recognition of Malaysian Sign Language Medical Signs Using Pose-Based Transformers*
- Title on the lecturer's review sheet: *Signer Independent BIM Medical Sign Recognition*

### B2. Problem background
- Deaf patients in Malaysia often struggle to explain their symptoms, because few health staff understand BIM. Malaysia has only about 60 active sign language interpreters for some 54,000 people with hearing disabilities (Lo & Hilmy, 2026). Deaf patients also report errors in diagnosis and medication (Monash University Malaysia, n.d.). This last citation was dropped from the submitted proposal and should be restored in the report.
- Medical sign language recognition is active in other sign languages, including Italian, Saudi, Brazilian and Turkish. An Italian Sign Language model reached 99.44% accuracy at an ICCV 2025 workshop (Islam et al., 2025). BIM has much less work, mostly on static signs, small vocabularies and self-collected data.
- Many studies test on the same people they trained on, and accuracy falls for new people. A Saudi Sign Language model dropped from 99.02% to 77.71% on unseen signers (Elhassen et al., 2025). A 2026 UNIMAS study found that models using raw video failed on unseen BIM signers (Chong et al., 2026b).

### B3. Problem statement (corrected wording for the final report)
1. Earlier Malaysian medical sign work recognised single images (a 2023 UiTM YOLOv7 translator), and we found no published, reproducible results on MSL medical sign videos. There is no benchmark for recognising isolated BIM medical signs from video.
2. Many sign recognition models are tested on the same people they were trained on, yet a hospital tool must work for patients it has never seen. Accuracy can fall sharply for new signers (Elhassen et al., 2025; Chong et al., 2026b).
3. Pose-based Transformers are state of the art for isolated sign recognition in other languages (SPOTER; TransSLR), but it is not known whether they beat a simpler recurrent model on a small BIM medical dataset with new signers.

Two lines of the submitted proposal are no longer accurate and must not be reused:
- "We found no published deep learning results for MSL medical signs." The 2023 UiTM YOLOv7 project contradicts this.
- "We found no comparison of the two [keypoint and video models] for MSL." UNIMAS compared keypoint-based and raw-video input for continuous BIM in 2026.

### B4. Objectives (revised for the final project; suggested wording)
1. To build a signer-grouped benchmark from the MSL Medical dataset, by extracting MediaPipe keypoints for the 40 word-level medical signs and documenting sign coverage per signer, missing keypoints and class counts per fold.
2. To develop a keypoint BiLSTM baseline and a pose-based Transformer, and evaluate both with leave-one-signer-out testing using a separate validation signer, reporting macro F1 for each held-out signer.
3. To analyse which design choices affect accuracy on unseen signers through ablation and efficiency experiments, and to demonstrate the best model in a simple web prototype.

### B5. Target users and beneficiaries (new section required by A5)
- Researchers and developers working on BIM technology, who gain a public, reproducible benchmark with results on unseen signers.
- In future: Deaf BIM users at clinics and hospitals, and front-line health staff (registration counters, nurses, doctors) when no interpreter is available. The prototype is a proof of concept, not a clinical tool.
- The Deaf community organisations behind the dataset, such as the Sarawak Society for the Deaf, which released it to encourage this kind of research.

### B6. Significance
- Research: the first published results on the MSL Medical dataset that test on unseen signers, showing how much accuracy drops for each new person.
- Practice: shows whether light keypoint models are fast enough for an ordinary laptop.
- Community: a step towards tools that help Deaf patients communicate medical terms.

### B7. Scope and limitations
- In scope: isolated recognition of the 40 word-level medical signs, from ordinary RGB video. Output is the predicted sign in Malay and English.
- Out of scope: the dataset's 10 sentence clips, continuous recognition or translation, sign generation, testing with patients.
- Limitations:
  - small data, about 21 clips per sign
  - only 7 signers, all recorded through a Sarawak collaboration, so regional BIM variation is not covered
  - facial expressions are not modelled, because face keypoints are excluded

---

## Part C. Dataset

### C1. Source
- **Name:** Malaysian Sign Language in Medical Context ("MSL Medical"). Kaggle subtitle: "MSL Medical Sign Language Recognition (SLR) and Sign Language Production (SLP)".
- **Links:**
  - Kaggle: https://www.kaggle.com/datasets/arkuuu21/msl-medical
  - Project page: https://arekku21.github.io/MSL-Medical
  - GitHub: https://github.com/Arekku21/MSL-Medical
- **Creators:** Alec Vince Abuan, Masrur Zahin Rahman, Alison Dwyne Abuan and Ts. Dr. Sue Han Lee, from Swinburne University of Technology Sarawak. Collected with the Sarawak Society for the Deaf and the Sarawak Deaf Community Services Association.
- **Year and licence:** 2023, version 1.0.0, CC0 1.0 (public domain).
- **Other versions:** the project page also lists a training and test set, a raw dataset, a Sarawak Society for the Deaf set and a Swinburne set.

### C2. Contents
- 50 classes in total: 40 word-level medical signs (glosses) and 10 sentences. We use only the 40 glosses.
- Kaggle provides `msl_medical_train_kaggle_fixed.csv` (676 videos) and `msl_medical_test_kaggle_fixed.csv` (159 videos), 835 videos in total. Labels 0 to 39 equal the sign number minus 1.
- A public notebook shows the videos at `/kaggle/input/msl-medical/dataset_2/dataset_2/<file>.mp4`. That folder also holds sentence clips (sign numbers 41 to 50), so filter to sign numbers 1 to 40.
- **File names:** `<Signer>_<SignNumber>_<Take>.mp4`, with takes a, b and c. For example, `Ernest_34_c` is Ernest's third take of sign 34.
  - Parse from the right, because one signer name contains an underscore (`Sue_mum_21_a`).
  - At least one file appears with an uppercase take letter (`Albert_24_C`), so lower-case the take when parsing.
- **Signers (7):** Amy, Albert, Choo, Ernest, Joel, Sue, Sue_mum. Sue_mum is presumably Sue's mother. Treat her as a separate signer, and check whether the two have similar results.
- **The given train/test split is signer-dependent:** the same 7 people appear in both parts.
- **Size:** 835 videos, about 21 per sign. 7 signers x 3 takes x 40 signs = 840, so coverage is probably almost complete, with about 5 clips missing. The coverage table must confirm this.
- **Sign names:** examples include Demam (fever), Batuk (cough), Perut (stomach) and Sakit Perut (stomach ache). Perut and Sakit Perut are an expected confusion pair. The GitHub repo has no label map. The order inferred earlier from the Kaggle class list (1 Badan, 34 Bedah, 40 Perut) must be confirmed before use.

### C3. Existing use of this dataset
- Kaggle shows one public notebook, "SLDfyp" by Soham Mandal, from about 2024. It runs Kaggle's starter code, which lists the files, and its output has one `.npy` array per video. It trains no model and reports no results. It has been copied 12 times, so others may be working on the dataset privately.
- The project page links no paper and gives no accuracy figures. It shows a "Video Recognition Output Example" GIF.
- We found no published paper with recognition results on this dataset.

### C4. Checks to run first
1. Coverage table: clip counts for each signer and sign, and a list of missing clips.
2. Video facts: duration, frame count, frame rate and resolution for each clip.
3. MediaPipe detection rate for each clip: the share of frames with a left hand, a right hand and a pose detected.
4. Confirm the label names and the sign-number mapping.
5. Choose the starting subset: signs recorded by all 7 signers (or by most), as the review asks.

---

## Part D. The plan before and after the review

| Part | Before (submitted proposal) | After (review and group guidelines) |
|---|---|---|
| Signs | All 40 signs from the start | Start with the signs most signers recorded, then expand to all 40 |
| Models | 3: keypoint LSTM, keypoint Transformer, CNN–LSTM on raw video | 2: keypoint BiLSTM (the simple model to beat) and keypoint Transformer (the main model). CNN–LSTM only if time is left |
| Testing | The dataset's own split (676 train, 159 test, same people) plus leave-one-signer-out | Leave-one-signer-out is the main test, with a separate validation signer in every round. The given split is optional, only to show the seen-to-unseen drop |
| Data rules | Not stated | State how missing hands are filled, augment training clips only, and report clip counts per sign for each round |
| Results | Overall scores: accuracy, macro F1, ROC–AUC, top-5 and others | Macro F1 for each of the 7 test signers, with the average and spread, plus examples of confused signs such as Perut and Sakit Perut |
| Extra experiments | None | Ablations (turn off one step at a time) and an efficiency table |
| App | Flask page, part of the main plan | Small Flask upload page, built last |
| How the result is described | A first step towards a tool for Deaf patients | A benchmark for isolated-sign recognition on this dataset |
| Report | Proposal sections | Adds an "Existing solutions & SOTA" section comparing similar projects, research and market products |

What stays the same:
- the topic and the dataset
- MediaPipe keypoints (75 points, 32 frames)
- shoulder normalisation
- the LSTM and the Transformer
- the focus on signers the model has never seen

---

## Part E. Revised methodology and build plan

### E1. Data pipeline
1. **Parse** the file names into a metadata table: path, signer, sign number, take, label. Keep sign numbers 1 to 40 only.
2. **Coverage:** build the signer x sign count table. Choose the starting subset.
3. **Keypoint extraction:** run MediaPipe Holistic on every frame. Keep 33 pose landmarks, 21 left-hand landmarks and 21 right-hand landmarks, 75 points with x, y and z each (225 values per frame). Pose visibility scores are optional. Face landmarks are not used. Use the legacy `mp.solutions.holistic` API or the newer Tasks Holistic Landmarker, whichever works with the installed MediaPipe version.
4. **Missing keypoints:** when a hand is not detected in a frame, fill it with zeros and add a presence flag for each hand. Optionally interpolate short gaps of a few frames. Log the share of missing frames per clip. Report clips with no hands detected at all, and say how they are handled.
5. **Fixed length:** resample each clip to 32 frames by uniform sampling or interpolation.
6. **Normalisation:** centre each frame on the midpoint between the shoulders (pose landmarks 11 and 12) and divide by the shoulder width. This removes differences in distance from the camera and body size.
7. **Augmentation, training clips only:** small rotations (about ±10 to 15 degrees), scaling (about ±10%), speed changes (temporal resampling about 0.8 to 1.2x) and random frame dropping. Never mirror horizontally, because that swaps the signing hand.
8. **Cache** the keypoints as one `.npy` file per clip, plus the metadata CSV, so extraction runs once.

### E2. Models
- **Baseline: keypoint BiLSTM.** Two bidirectional LSTM layers (hidden size about 128), pooling over time, dropout, and a linear classifier.
- **Proposed: keypoint Transformer, SPOTER-style.** Project each 225-value frame vector to an embedding, add learned position encodings, then 2 to 4 encoder layers with 4 to 8 attention heads, a class token or mean pooling, and dropout. Keep it small to suit about 800 clips.
- **Stretch: CNN–LSTM on raw frames.** Frozen ImageNet-pre-trained MobileNetV2 features for each frame, then an LSTM.
- **Training, same for both models:**
  - cross-entropy loss (label smoothing optional)
  - Adam or AdamW
  - early stopping on the validation signer only
  - fixed random seeds
  - the same epoch budget for both models

These sizes are starting points to tune on the validation signer, never on the test signer.

### E3. Evaluation protocol: leave-one-signer-out
Each round holds out one signer for testing and one other signer for validation, and trains on the remaining 5. The validation signer decides when training stops and which settings to keep. The test signer is never used for training or tuning. Sue and Sue_mum are kept apart as test and validation pairs, in case their signing is similar.

| Round | Test signer | Validation signer | Training signers |
|---|---|---|---|
| 1 | Amy | Albert | Choo, Ernest, Joel, Sue, Sue_mum |
| 2 | Albert | Choo | Amy, Ernest, Joel, Sue, Sue_mum |
| 3 | Choo | Ernest | Amy, Albert, Joel, Sue, Sue_mum |
| 4 | Ernest | Joel | Amy, Albert, Choo, Sue, Sue_mum |
| 5 | Joel | Sue | Amy, Albert, Choo, Ernest, Sue_mum |
| 6 | Sue | Amy | Albert, Choo, Ernest, Joel, Sue_mum |
| 7 | Sue_mum | Amy | Albert, Choo, Ernest, Joel, Sue |

- **Absent classes:** if a test signer lacks some signs, compute macro F1 over the signs that signer has, and say so. Report clip counts per sign for every round.
- **Optional:** also train and test on the given 676/159 split, which has the same signers in both parts, to show the seen-to-unseen drop.
- **Optional:** repeat with 3 random seeds and report the spread.
- **Final demo model:** after the experiments, retrain the best setup on all signers, keeping one signer for validation.

### E4. Metrics and reporting
- **Main:** macro F1 for each held-out signer, plus the mean and standard deviation across the 7 signers.
- **Also report:**
  - accuracy
  - top-5 accuracy, which suits a demo where the user confirms from a short list
  - a confusion matrix, with examples of confused similar signs such as Perut and Sakit Perut
  - clip counts per sign for each round
  - the seen-to-unseen gap (optional)
  - efficiency: parameter count, CPU time per clip, training time
- **Lower priority:** macro ROC–AUC (one-vs-rest), which was in the proposal.
- **Paired comparison of the two models across the 7 rounds:** a Wilcoxon signed-rank test. With 7 pairs, the smallest possible two-sided p-value is about 0.016, so only a win on every signer can reach p < 0.05. Report it honestly either way.

### E5. Experiments
| No. | Experiment | What it answers |
|---|---|---|
| Exp 1 (core) | BiLSTM vs Transformer under leave-one-signer-out, with the same data and training budget | Does a pose Transformer beat the usual recurrent model on new signers? |
| Exp 2 | Seen signers (given split) vs unseen signers (leave-one-signer-out) | How much accuracy is lost for a new person? |
| Exp 3 (ablation, on the better model) | Without shoulder normalisation; without augmentation; hands only vs hands and body; optionally 16, 32 or 64 frames; optionally with or without the missing-hand flags | Which preparation steps matter for new signers? This is the "different data preparation" novelty route |
| Exp 4 | Efficiency: parameters, model size, CPU time per clip (MediaPipe extraction timed separately), training time | Can it run on an ordinary laptop? |
| Exp 5 (stretch) | CNN–LSTM on raw frames, on all or some rounds | Do keypoints generalise better than raw video for isolated medical signs, and at what cost? |
| Comparison with SOTA | Base the proposed model on SPOTER. In the discussion, compare our seen-to-unseen drop with published ones (Saudi, UNIMAS) | Where do we stand against current approaches? |

Workflow: get Exp 1 working on the starting subset first, then expand to all 40 signs, then run Exps 2 to 4, and Exp 5 only if time allows.

### E6. Prototype (functional proof of concept)
- A Flask web page: upload a short sign clip, then MediaPipe, preprocessing and the best model run, and the page shows the top 3 signs in Malay and English with confidence scores. Drawing the keypoints on the video is optional.
- Built last, once the best model is chosen. A real-time webcam version is future work.

### E7. Tools and compute
- **Libraries:** Python 3, PyTorch, MediaPipe, OpenCV, NumPy, pandas, scikit-learn, SciPy (for the Wilcoxon test), matplotlib, Flask.
- **Compute:** Kaggle Notebooks (free GPU) or Google Colab. Keypoint models are small and also train on a CPU. MediaPipe extraction runs once and is cached.
- **Code:** a GitHub repository, which is a required deliverable.

### E8. Suggested repository layout and build order

```text
msl-medical-sign/
  README.md
  configs/                 # one YAML file per experiment
  data/                    # gitignored: raw videos, cached keypoints
  src/
    parse_dataset.py       # file names -> metadata.csv; coverage table
    extract_keypoints.py   # MediaPipe Holistic -> .npy per clip
    preprocess.py          # resample to 32 frames, normalise, missing-hand handling
    augment.py             # training-only augmentation (no mirroring)
    splits.py              # leave-one-signer-out rounds with a validation signer
    models/bilstm.py
    models/transformer.py
    train.py
    evaluate.py            # per-signer macro F1, confusion matrices, class counts
    efficiency.py          # parameters, CPU time per clip
    stats.py               # Wilcoxon test across rounds
  notebooks/               # Kaggle notebooks that call src/
  app/                     # Flask prototype (built last)
  results/                 # CSV logs and figures
```

Build order:
1. Parse the file names and build the coverage table (no GPU needed).
2. Extract and cache the keypoints (CPU, run once).
3. Leave-one-signer-out splits, then the BiLSTM end to end on the starting subset.
4. Add the Transformer.
5. Expand to all 40 signs and run the full leave-one-signer-out for both models.
6. Run the ablations, the efficiency measurements and the statistics.
7. Build the Flask prototype.
8. Stretch: the CNN–LSTM.

### E9. Justification of the main decisions
| Decision | Reason |
|---|---|
| Keypoints instead of raw pixels | They remove background, clothing, skin tone and lighting, which should help with new people. The input is tiny (225 values per frame), so training is fast on about 800 clips and the model runs on a laptop. UNIMAS (2026) found keypoint-based input generalised better than raw video for unseen BIM signers |
| MediaPipe Holistic | Free, runs on a CPU, and gives body and both hands in one pass (Lugaresi et al., 2019) |
| No face landmarks | Keeps the input small. Facial expressions carry meaning in sign language, so this is a stated limitation and future work |
| 32 frames | Long enough for one isolated sign, and a fixed length is needed for batching. Exp 3 can test 16 and 64 |
| Shoulder normalisation | Removes differences in camera distance and body size between signers |
| No mirroring | Mirroring swaps the signing hand and can change the sign |
| Augmentation on training clips only | Simulates natural variation between people while keeping the test honest |
| BiLSTM baseline | The model most MSL projects already use with MediaPipe, so it is a fair "what people usually do" baseline |
| Transformer as the main model | Attention looks at all frames at once. Pose Transformers (SPOTER, TransSLR) are a current SOTA approach for isolated signs |
| Leave-one-signer-out with a validation signer | Matches real use (a new patient), uses all the data over 7 rounds, and never tunes on the test person |
| Macro F1 | Every sign counts equally, so weak signs are not hidden by strong ones |
| Results for each signer | Shows how much performance changes between people, as the review asks |
| Flask | The course's suggested web framework, and easy to connect to a Python model |

### E10. Rules to follow
- Split by signer, never by clip, for the main results.
- Never use the test signer for training, early stopping or choosing settings.
- Augment training clips only, and never mirror.
- Use identical preprocessing at training and test time, and in the Flask app.
- Give both models the same data, training budget and seeds.
- Log every run (configuration, round, scores) to a CSV file.
- Report negative results with an explanation. The lecturer accepts them.

---

## Part F. Existing work, SOTA and what makes us different

### F1. Closest existing work
| Work | Data | Task and input | Method | Tests on unseen signers? | Relevance |
|---|---|---|---|---|---|
| SLDfyp, Kaggle notebook (Soham Mandal, about 2024) | MSL Medical | None (file listing, one array per video) | No model | No | The only public code on our dataset |
| MSL Medical project page (Swinburne Sarawak, 2023) | MSL Medical | Dataset release | Demo GIF only | Not reported | No published metrics |
| Swinburne two-way BIM communication system (unveiled November 2024) | BIM | Recognition and production demo | Not published | Unknown | Built by the dataset's own team |
| UiTM degree project: "Medical Sign Language Translator in Healthcare Facility using YOLO version 7" (Zaini, 2023) | Probably BIM medical signs, own images | Single images, object detection | YOLOv7 (mAP about 0.95, F1 above 0.8 in the abstract) | Not mentioned | Closest Malaysian medical sign work. Static images, no motion |
| Malaysian Best Final Year Project award (LinkedIn post, date unknown) | 173 medical-focused signs. Language and dataset unknown | Dynamic, hand and arm landmarks | MediaPipe and Bi-LSTM in a two-way patient–doctor web app | Unknown | Very similar idea to our baseline and demo. University and evaluation unknown, because the post could not be opened |
| UNIMAS signer adaptation, preprint (Chong et al., 2026b) | BIM-SSD-V2 (3,143 samples) plus a separate unseen-signer set | Continuous recognition (sign to gloss) | Stickman images from MediaPipe keypoints vs raw video, Two-Stage Signer Adaptation Training | Yes | Raw-video models failed on unseen signers. Their method cut unseen-signer error (WER) from 88.50% to 41%. Supports our keypoint choice. Sentences, not isolated medical signs |
| BIM-SSD dataset (Chong et al., 2026a), Data in Brief | Dynamic BIM: alphanumerics, words, phrases, sentences. V1 has 4,858 video, gloss and translation samples from 4 signers | Dataset | MediaPipe keypoints provided | Not applicable | Newer general BIM dataset, not medical |
| MySign (Shen et al., 2026), NeurIPS 2026 Datasets track | 1,000 BIM glosses x 5 Deaf signers, motion capture | Sign generation and recognition | Skeleton only, no video | Provides a signer-independent split (4 train, 1 test) | Large isolated BIM data, but motion capture, not ordinary video, and not medical |
| UNIMAS: "Malaysian Sign Language Recognition Using 3D Hand Pose Estimation" (Kavishaalini & Lim, 2023) | Basic BIM signs | Dynamic | MediaPipe 3D hand keypoints and LSTM | Not checked | Typical keypoint and LSTM approach for BIM |
| UNIMAS: "Real-time Bahasa Isyarat Malaysia Recognition System for Greeting Gestures" (CITA 2025) | 10 greetings, 30 participants (Penang Deaf Association) | Dynamic | VGG16 with MediaPipe hand detection | Not checked | Recent BIM work, not medical |
| UiTM: MYsign (Abu Mangshor & Shamsul Rizad, 2022); "MSL recognition using LSTM" (Mohamad Nizam, 2024); "A Framework for MSL Recognition using Deep Learning Initiatives" (Md Jelas) | Own small datasets (MYsign: 5 classes, 200 videos) | Dynamic | LSTM, with MediaPipe in the framework paper | Not checked | Shows that LSTM on BIM is common |
| Khan et al. (2021); "Evaluating the Efficiency of CBAM-Resnet Using Malaysian Sign Language" (2022) | Images; 2,071 videos of 19 dynamic signs | Images and video | CBAM-ResNet CNN | Not checked | Earlier MSL deep learning |
| MyWSL2023 dataset (Johari et al., 2023) | 3,500 images, 10 static words, 5 participants | Static images | Dataset | Not applicable | Earlier MSL data is static |
| Saudi continuous SL (Elhassen et al., 2025) | Saudi Sign Language, including hospital-oriented sentences | Continuous | Vision Transformer | Yes: 99.02% to 77.71% | Evidence that unseen-signer testing matters |
| FusionEnsemble-Net (Islam et al., 2025) | Italian medical signs (MultiMedaLIS) | Isolated, multimodal | Attention-based ensemble | Not checked | 99.44% at an ICCV 2025 workshop |
| MediSign (IEEE Access, 2024) | Word-level medical signs (language not checked) | Video | Attention-based CNN-BiLSTM | Not checked | Medical sign recognition elsewhere |
| SPOTER (Boháček & Hrúz, 2022); BdSL-SPOTER (2026) | Word-level ASL and others; Bengali | Isolated, pose | Pose-based Transformer | Varies | The SOTA design our Transformer follows |
| TransSLR (Yen et al., 2026) | Central African Sign Language, CASL-W60 (60 signs; previous best 69.93%) | Isolated, pose | Lightweight temporal Transformer on normalised 64-frame pose sequences, compared with RGB and multimodal approaches | Not checked | Very close to our design for a low-resource language |
| Others to read | Italian MultiMedaLIS dataset (Caligiore et al., 2024); DiSPLaY Multimodal MedSLset (IEEE DataPort); Captar-Libras medical corpus (JMIR Human Factors, 2026); systematic review of sign language recognition for Deaf health care (Marcolino et al., 2026); Icelandic isolated sign recognition in a low-resource setting (arXiv:2609.25862); Turkish Sign Language health translator (GitHub graduation project with MediaPipe, LSTM and Transformer plans) | | | | |

### F2. Limitations of existing work, and our opportunity
- Nobody has published results on the MSL Medical videos. Only a starter notebook exists.
- Malaysian medical sign work so far either uses single images (UiTM 2023) or is unpublished with unknown evaluation (the Best FYP project).
- Testing on unseen BIM signers has been done for continuous sentences (UNIMAS 2026) and offered as a split for motion-capture data (MySign), but not for isolated medical signs from ordinary video.
- We found no pose Transformer applied to isolated BIM signs.
- Many MSL projects use small self-collected data without saying whether test signers were also in training.

### F3. What makes our project different (uniqueness statement)
Earlier Malaysian medical sign projects recognised single images or did not report results on new signers, and nobody has published results on the MSL Medical videos. This project is the first benchmark of isolated BIM medical signs on signers the model has never seen. It compares a recurrent baseline with a pose-based Transformer signer by signer, and uses ablations to explain which preparation steps help for new people.

Evidence to collect:
- the table of per-signer macro F1
- the seen-to-unseen gap
- the ablation table
- the efficiency table
- the Wilcoxon test
- the comparison table above

### F4. Alternatives we considered (thought process)
- **At the topic stage:**
  - The team's own FYPs:
    - F1 fan sentiment with LLMs: own data collection and labelling burden, and Reddit API access closing.
    - FakeReview-Detect: the method was already common on Kaggle.
    - WasteWise: needed manual clean/dirty labels. A sample check of the RealWaste dataset found only about 15% dirty items.
  - Kaggle candidates: the SAFE fall-sound dataset, WasteWise clean/dirty on RealWaste, and a durian RGB-D dataset.
  - MSL Medical ranked first: a real social need, a recent CC0 dataset, almost unused on Kaggle, and a clear novelty gap.
- **At the method stage:**
  - Static-image CNNs or YOLO (used in earlier MSL work) cannot model motion.
  - Raw-video CNN–LSTM is heavier and depends on appearance, so it is kept as stretch work.
  - 3D CNNs such as I3D are too heavy for 835 clips on free GPUs.
  - Skeleton graph networks such as the ST-GCN family are a possible extra SOTA comparison if time allows.
  - Face keypoints were excluded for size.
  - A random split was rejected because it hides the new-person problem.

### F5. Draft answers to the lecturer's six questions
1. **Why this approach?** Keypoints remove appearance differences between people, are light enough for small data and ordinary laptops, and testing on unseen signers matches real use with new patients.
2. **What alternatives did you consider?** See F4.
3. **What experiments did you conduct?** Exps 1 to 5 in E5.
4. **What did you discover?** To be filled in after the experiments, for example how large the drop for new signers is, which signers are hardest, and whether the Transformer beats the BiLSTM.
5. **How is your solution different?** See F3.
6. **What evidence supports your claims?** The per-signer tables, the ablation and efficiency tables, the statistical test, and the comparison with published results.

### F6. Still to research
- **Market and existing products** (the lecturer flagged this): BIM learning apps and dictionaries, sign language interpreting services, and commercial sign recognition products. We have not researched these yet. Verify every claim before writing it.
- **The Best FYP project:** the university, the dataset and how it was tested.
- Read the full UNIMAS signer adaptation preprint, and check whether MySign reports recognition baselines.

---

## Part G. Risks, deliverables, report format and timeline

### G1. Risks and mitigations
| Risk | Mitigation |
|---|---|
| Small data (about 21 clips per sign), so overfitting | Small models, augmentation, dropout, early stopping on the validation signer; report the spread across signers |
| The Transformer loses to the BiLSTM | Acceptable: report it and explain it (for example, too little data for attention) |
| MediaPipe misses hands in fast movements | Presence flags, short-gap interpolation, and the missing rate reported per clip |
| Missing clips or absent classes for some signers | Coverage table, clip counts per round, macro F1 over the signs present |
| Sue and Sue_mum may sign alike | Keep them apart as test and validation pairs, and compare their results |
| Regional BIM variation (all signers recorded through a Sarawak collaboration) | State it as a limitation |
| Running out of time | Build order in E8: core first, the prototype last, the CNN–LSTM only if time allows |

### G2. Deliverables (from A5 section 8)
- Project report
- Source code and GitHub repository
- Dataset or dataset references
- Experimental results
- Functional prototype
- Presentation slides
- System demonstration

### G3. Report structure and format
- **Structure:** follow A5 sections 1 to 7, then the references and appendices.
- **The team's usual report format:**
  - a UiTM cover page (logo, faculty, programme, title, a names table with student ID and class, course, lecturer)
  - a table of contents with dot leaders
  - headings numbered 1.0, 2.0 and so on
  - Times New Roman 12, justified
- The 3-page limit and compact title block in A4 applied to the proposal only.

### G4. Timeline (fill in the final deadline: ______)
| Phase | Work |
|---|---|
| 1 | Parse the files, build the coverage table, extract and cache keypoints |
| 2 | BiLSTM and Transformer on the starting subset with leave-one-signer-out |
| 3 | All 40 signs, full results, ablations, efficiency, statistics |
| 4 | Flask prototype, report, slides, demo |
| Stretch | CNN–LSTM on raw frames |

---

## Part H. Open questions for reviewers
1. Is the scaled-down scope enough for an A grade under the lecturer's criteria, or should one more thing be added, such as a skeleton graph network as a second SOTA comparison?
2. For about 800 clips, which works best: a plain Transformer encoder, a SPOTER-style model, or a 1D-CNN and Transformer hybrid?
3. With only 7 signers, is rotating the validation signer sound, or is there a better scheme?
4. What is the best way to handle missing hands and signs absent for some signers?
5. Which existing systems or market products in Malaysia should we compare with?
6. Is there a cheap experiment that would make the project clearly more unique within this scope?
7. Is a Flask upload page enough as the "functional prototype", given that the review called Flask stretch work but the group guidelines list a prototype and demo as deliverables?

---

## Part I. References

### I1. References from the submitted proposal (APA 7)
- Abuan, A. V., Rahman, M. Z., Abuan, A. D., & Lee, S. H. (2023). *Malaysian Sign Language Medical Dataset* (Version 1.0.0) [Data set]. Kaggle. https://www.kaggle.com/datasets/arkuuu21/msl-medical
- Elhassen, S., Al Khuzayem, L., Alhothali, A., Alzamzami, O., & Alowaidi, N. (2025). *Continuous Saudi Sign Language recognition: A vision transformer approach* (arXiv:2509.03467). arXiv. https://arxiv.org/abs/2509.03467
- Islam, M. M., Haque, M. R., Raju, S. M. T. U., & Karray, F. (2025). FusionEnsemble-Net: An attention-based ensemble of spatiotemporal networks for multimodal sign language recognition. In *Proceedings of the IEEE/CVF International Conference on Computer Vision Workshops*. https://arxiv.org/abs/2508.09362
- Khan, R. U., Khattak, H., Wong, W. S., AlSalman, H., Mosleh, M. A. A., & Rahman, S. M. M. (2021). Intelligent Malaysian Sign Language translation system using convolutional-based attention module with residual network. *Computational Intelligence and Neuroscience, 2021*, Article 9023010. https://doi.org/10.1155/2021/9023010
- Lo, A., & Hilmy, I. (2026, November 9). Signs of hope at health screening. *The Star*. https://www.thestar.com.my/news/nation/2026/11/09/signs-of-hope-at-health-screening
- Lugaresi, C., Tang, J., Nash, H., McClanahan, C., Uboweja, E., Hays, M., Zhang, F., Chang, C.-L., Yong, M. G., Lee, J., Chang, W.-T., Hua, W., Georg, M., & Grundmann, M. (2019). *MediaPipe: A framework for building perception pipelines* (arXiv:1906.08172). arXiv. https://arxiv.org/abs/1906.08172
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. In *Advances in Neural Information Processing Systems* (Vol. 30). https://arxiv.org/abs/1706.03762
- To restore: Monash University Malaysia. (n.d.). *HEAlthcaRe needs of the Deaf (HEARD)*. https://www.monash.edu/mats/projects/healthcare-needs-of-the-deaf-heard

### I2. Additional sources found (check the details and format in APA before citing)
- Chong, Y. T., et al. (2026a). A dynamic Malaysian sign language dataset for sign language recognition and translation. *Data in Brief, 65*, 112511. https://doi.org/10.1016/j.dib.2026.112511
- Chong, Y. T., et al. (2026b). *Two-Stage Signer Adaptation Training for continuous Malaysian Sign Language recognition* [Preprint]. SSRN. https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6967786
- Shen, J., et al. (2026). *MySign: A high-fidelity motion-capture dataset for 3D sign generation in Bahasa Isyarat Malaysia* (arXiv:2611.11115). https://arxiv.org/abs/2611.11115
- Yen, W. L., Johnny, S., Olufemi, V. T., Aaron, E., & Busogi, M. (2026). *TransSLR: A lightweight transformer for sign language recognition* (arXiv:2608.06407). https://arxiv.org/abs/2608.06407
- Boháček, M., & Hrúz, M. (2022). Sign pose-based transformer for word-level sign language recognition. In *Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision Workshops*.
- BdSL-SPOTER: A transformer-based framework for Bengali Sign Language recognition with cultural adaptation (2026). Cited in arXiv:2609.25862. Find the original.
- *Isolated sign language recognition for Icelandic Sign Language: Experiments in a low-resource setting* (2026). arXiv:2609.25862. https://arxiv.org/abs/2609.25862
- Zaini, N. Q. (2023). *Medical sign language translator in healthcare facility using YOLO version 7 algorithm* [Bachelor's degree project, Universiti Teknologi MARA]. https://ir.uitm.edu.my/89014/1/89014.pdf
- Mohamad Nizam, N. A. I. (2024). *Malaysian Sign Language recognition using LSTM* [Degree thesis, Universiti Teknologi MARA, Terengganu]. https://ir.uitm.edu.my/id/eprint/96519
- Abu Mangshor, N. N., & Shamsul Rizad, M. D. S. (2022). MYsign: Malaysian sign language recognition system. *APS Proceedings, 1*(1), 350–354. https://ir.uitm.edu.my/id/eprint/136531/
- Md Jelas, I. (n.d.). *A framework for Malaysian Sign Language recognition using deep learning initiatives*. https://ir.uitm.edu.my/74956/2/74956.pdf
- Kavishaalini, P., & Lim, P. C. (2023). Malaysian Sign Language recognition using 3D hand pose estimation. IEEE. https://ieeexplore.ieee.org/document/10007170
- *Real-time Bahasa Isyarat Malaysia recognition system for greeting gestures* (2025). 14th International Conference on Information Technology in Asia (CITA). https://ieeexplore.ieee.org/document/11198728
- *Evaluating the efficiency of CBAM-ResNet using Malaysian Sign Language* (2022). *Computers, Materials & Continua, 71*(2). https://doi.org/10.32604/cmc.2022.022471
- Johari, R. T., Ramli, R., Zulkoffli, Z., & Saibani, N. (2023). MyWSL: Malaysian words sign language dataset. *Data in Brief, 49*, 109338. https://doi.org/10.1016/j.dib.2023.109338
- *MediSign: An attention-based CNN-BiLSTM approach of classifying word level signs for patient-doctor interaction in hearing impaired community* (2024). *IEEE Access*. https://researchonline.ljmu.ac.uk/24627/
- Caligiore, G., Mineo, R., Spampinato, C., Ragonese, E., Palazzo, S., & Fontana, S. (2024). Multisource approaches to Italian Sign Language (LIS) recognition: Insights from the MultiMedaLIS dataset. CLiC-it 2024. https://aclanthology.org/2024.clicit-1.17.pdf
- *DiSPLaY Multimodal MedSLset (Medical Sign Language Set)*. IEEE DataPort. https://doi.org/10.21227/5gsb-fb69
- Marcolino, M. S., et al. (2026). Innovations in deaf health care communication: Systematic review of sign language recognition systems. *Journal of Medical Internet Research, 28*, e70417. https://doi.org/10.2196/70417
- *On the design of a sign language corpus of medical terms for automatic translation systems: Mixed methods approach* (Captar-Libras) (2026). *JMIR Human Factors*. https://humanfactors.jmir.org/2026/1/e72789
- Swinburne unveils 2-way sign language communication system for BIM. (2024, November 20). *The Borneo Post*. https://www.theborneopost.com/?p=1222329
- SLDfyp Kaggle notebook (Soham Mandal). https://www.kaggle.com/code/shanxmortimer/sldfyp
- Best Final Year Project posts (LinkedIn): https://my.linkedin.com/in/choe-win and https://my.linkedin.com/in/alvin-aw19
- Turkish Sign Language health translator (GitHub graduation project). https://github.com/Fahriyeelifdikci/tid-health-translator

---

## Appendix. The proposal as submitted (body text; cover page omitted)

```text
Introduction

Deaf patients in Malaysia often struggle to explain their symptoms, because few health staff understand Bahasa Isyarat Malaysia (BIM). The country has only about 60 active sign language interpreters for some 54,000 people with hearing disabilities (Lo & Hilmy, 2026). Deaf patients also report errors in diagnosis and medication.

Deep learning now makes automatic sign recognition from ordinary video practical. MediaPipe extracts hand and body keypoints from each frame (Lugaresi et al., 2019), and Transformers learn how those keypoints move (Vaswani et al., 2017). Medical sign recognition is active for other languages; an Italian Sign Language model reached 99.44% accuracy at an ICCV 2025 workshop (Islam et al., 2025).

Malaysian Sign Language (MSL) has received far less attention, and earlier work mostly recognised static signs from small vocabularies (Khan et al., 2021). The MSL Medical dataset, released in 2023 by Swinburne University of Technology Sarawak and the Sarawak Society for the Deaf, provides videos of 40 medical signs (Abuan et al., 2023). We found no published recognition results on it, so this project will build the first benchmark.

Problem Statement and Objectives

The problems this project addresses are:
- We found no published deep learning results for MSL medical signs, so there is no tested model that could support Deaf patients when no interpreter is available.
- Many sign recognition models are tested on the same people they were trained on, yet a hospital tool must work for patients it has never seen. A Saudi Sign Language model, for example, dropped from 99.02% to 77.71% when tested on unseen signers (Elhassen et al., 2025).
- Keypoint models are lighter than models that read raw video, but we found no comparison of the two for MSL, so it is unclear which suits ordinary hospital computers.

The objectives are:
1. To extract hand and body keypoints from all 835 videos of the 40 medical signs, and build a seen-signer split and a leave-one-signer-out split.
2. To develop and compare three deep learning models: a keypoint LSTM, a keypoint Transformer and a CNN–LSTM video baseline.
3. To evaluate them on seen and unseen signers using accuracy, macro F1-score and top-5 accuracy, and to demonstrate the best model in a web interface.

Project Scope and Significance

The project covers isolated recognition of the 40 word-level medical signs (835 videos) in the MSL Medical dataset. The dataset's 10 sentence clips, continuous translation and sign generation are out of scope. Input is ordinary RGB video; output is the predicted sign in Malay and English. The main limitations are the small data size, about 21 videos per sign, and the small group of signers. Regional BIM variation may lower accuracy, and the prototype will not be tested with patients.

The project matters in three ways. For Deaf patients, it is a first step towards a tool that recognises common medical terms when no interpreter is available. For research, it gives the first benchmark on this dataset and measures the accuracy drop on unseen signers. For practice, it tests whether compact keypoint models can match a heavier video model on ordinary laptops.

Proposed Methodology

Each video is turned into a moving skeleton of keypoints, three models are trained on it, and all are tested on seen and unseen signers (Figure 1). Earlier MSL studies applied CNNs to images (Khan et al., 2021); this project models keypoint movement and tests on new people.

[Figure 1. Project pipeline: sign video (835 clips, 40 signs) -> MediaPipe Holistic keypoints (75 points, 32 frames) -> three models (keypoint LSTM, keypoint Transformer, CNN-LSTM baseline) -> predicted sign (e.g. Demam (fever), Malay and English). Tested on seen signers (given split, 676 train, 159 test) and unseen signers (leave-one-signer-out, the main result).]

Dataset
The MSL Medical dataset (Abuan et al., 2023) is public on Kaggle under a CC0 licence and dates from 2023, meeting the 2019-onward rule. It holds 835 videos of 40 signs such as Demam (fever) and Batuk (cough). File names record signer, sign and take; Ernest_34_c is Ernest's third take of sign 34.

Preprocessing
MediaPipe Holistic extracts 33 body keypoints and 21 per hand from every frame, 75 points in all. Each video is resampled to 32 frames and normalised to the signer's shoulders, so distance and body size do not matter. Augmentation adds small rotations, scaling, speed changes and frame dropping; mirroring is avoided because it swaps the signing hand.

Models
1. A two-layer bidirectional LSTM on keypoints as the baseline.
2. A Transformer encoder on keypoints as the proposed model, letting every frame attend to every other.
3. A CNN–LSTM baseline, where an ImageNet-pre-trained MobileNetV2 reads raw frames and an LSTM classifies them. All use cross-entropy loss, the Adam optimiser and early stopping.

Evaluation and tools
The seen-signer test uses the dataset's split of 676 training and 159 test videos. The unseen-signer test uses leave-one-signer-out cross-validation, averaged over all signers. Work is done in Python with PyTorch, MediaPipe and scikit-learn on free Kaggle GPUs. A Flask page will show the top three predicted signs for an uploaded clip.

Performance Metrics
Macro F1-score on unseen signers is the main metric, since it reflects a new patient. Unseen-signer results are reported as mean ± standard deviation across the held-out signers.

Metric | Purpose
Accuracy | Overall share of videos recognised correctly
Macro precision, recall and F1-score | Correctness per sign, so weak signs are not hidden by strong ones
Macro ROC–AUC (one-vs-rest) and top 5 accuracy | Ranking quality; top 5 suits a demo where the user confirms from a short list
Confusion matrix | Shows similar signs that get mixed up, such as Perut and Sakit Perut
Seen–unseen gap | How much accuracy drops for new people
Inference time | Milliseconds per video on a laptop CPU

References: see Part I1.
```
