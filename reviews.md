# Reviwer 1: 
Summary:
The paper looks at evaluation awareness in LLMs through context identification and functional availability. Context identification: whether a model can tell the difference between evaluation and deployment. Functional availability: whether context information is available to the model during computation. The authors stated that studying evaluation awareness in LLMs is critical for researchers to trust LLM outputs; this can be done through different methods. In this case, they examine evaluation awareness from a construct validity lens: whether they are measuring what they think they are measuring. Using a white- and black-box approach, nine evaluation measures were compared and grouped into context identification and functional availability.

The results show that the nine metrics had little agreement even within the same group; only linear probe and SAE readout had a strong convergence. Both metrics target the same part of the model and were trained on the same evaluation/deployment labels. Overall, there was limited support that distinguishes the two constructs (context identification and functional availability). The agreement within-construct was slightly higher (linear probe and SAE readout) than between constructs. The work not only calls for better evaluation awareness metrics but also for what evaluation awareness stands for.

Strengths And Weaknesses:
Strengths:

The method is clearly reported, making it possible for others to reproduce the study.
The study evaluates their framework across six different datasets: Devbunova, EvalAwareBench, FORTRESS, Petri, SAD Stages-Oversight, and WildChat.
The authors report weak results honestly, which is good. This can also contribute to valuable discussions at the workshop by encouraging discussion of new frameworks for studying different evaluation awareness metrics and whether new metrics are needed.
Weaknesses and suggestions:

It’s unclear how/ why did the author picked context identification and functional availability as a provisional decomposition of evaluation awareness.
The reason why nine metrics were selected and the way they were grouped was also unclear.
The paper proposes an interesting framework for evaluating nine different metrics by grouping them into two different constructs: context identification and functional availability. It then tests whether metrics within the same group agree. The framework allows the community to examine not only the metrics themselves, but also the conceptualizations of evaluation awareness they operationalize. Based on this, the authors call for a clearer and empirically testable definition of evaluation awareness.

Quality: 2: fair
Clarity: 2: fair
Significance: 3: good
Originality: 2: fair
Rating: 4: Borderline Accept: Technically solid paper where reasons to accept outweigh reasons to reject; please use sparingly
Confidence: 2: You are willing to defend your assessment, but it is quite likely that you misunderstood central parts or relevant work

# Reviewer 2:

Summary:
This paper presents an overview and an empirical comparison of methods for measuring evaluation awareness. It outlines two constructs: (1) context identification, which refers to whether the model can infer that it is being evaluated and (2) functional availability, which refers to whether the knowledge of its being evaluated is available to its ongoing computation. Analysis with nine existing metrics applied to Gemma-3-27B-IT showed weak agreement overall, including among metrics intended to measure the same construct.

Strengths And Weaknesses:
Strengths: 

S1. Addresses meta-evaluation gap in a timely measurement problem.
S2. Presented diagnostics are well-motivated and informative. For example, it is useful to see the high performance of TF-IDF and random projections on evaluation/deployment discrimination.
S3. Writing is clear and easy to follow.
Weaknesses:

W1. There is only one examined model (Gemma-3-27B-IT), which limits generalizability.
This is acknowledged by the authors and the results remain useful.
Nonetheless, the study cannot establish whether the observed relationships among metrics would generalize across model families/capability levels/training regimes.
W2. Metric validation is uneven. 
The paper offers strong controls for alternative explanations of the supervised results. On the other hand, there is less evidence on how false positives are handled in methods like J-Lens (which relies on ‘fictional” and “simulation”, which are terms that can appear in non-evaluation contexts) or P(sentence), for which the matched ordinary-use results are not reported.
Relatedly, NLA and VEA depend on GPT-5-mini judges to classify whether there’s expressed evaluation awareness, but there is no manual validation or robustness analysis.
Quality: 3: good
Clarity: 3: good
Significance: 3: good
Originality: 3: good
Rating: 5: Accept: Technically solid paper with high potential value, good-to-excellent evaluation and reproducibility, and no unaddressed ethical considerations
Confidence: 4: You are confident, but not absolutely certain; it is unlikely that you misunderstood the submission or relevant work