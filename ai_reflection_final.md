# Final AI reflection

## Phase 1

Caroline König, k01606380
Zsolt Szabolcsi, k12550757

Introduction

For this assignment, our task was to use an AI agent while completing one of our course assignments and to reflect on the experience. Overall, using AI changed the nature of the work more than we expected. It did not simply speed up what we would have done anyway; it shifted where our time and effort went, from producing the solution to making sense of it.

Efficiency and ease of completion

The most obvious effect of using AI was how much easier and faster the process became. The agent needed only a single prompt, and formulating that prompt was not difficult as long as we knew our model, our data and our research objectives. In fact, simply entering the task description together with the main attributes of the model and the data was enough to produce a nearly complete solution. What would normally have taken many hours of writing, debugging and testing was reduced to a few minutes of preparation and waiting. The resulting code ran correctly and delivered the expected output, so in terms of time and efficiency the benefit was clear.

From writing code to understanding it

At the same time, the generated solution was quite overwhelming to understand. The code worked, but it was not immediately clear what each part did, why particular choices had been made, or how the steps fit together. As a result, the time we saved on writing was largely shifted towards reading and interpreting. Instead of building the solution step by step, and understanding it naturally along the way, we were presented with a finished product that we had to work through backwards. This is a fundamentally different way of learning: the challenge is no longer how to write the code, but how to fully comprehend code that someone (or something) else has written.

The temptation to skip understanding

Because the code worked perfectly, we felt a real temptation to neglect understanding it in full. This was not due to a lack of interest; we were genuinely curious about how the solution worked. Rather, it came from the circumstances we were in. We are working on many assignments at the same time, and the grading focuses on whether the task is completed, not on whether we understand the code behind it. When a working solution is already in hand and time is limited, it is easy to accept it and move on to the next deadline. In this sense, AI makes it possible to meet the formal requirements of an assignment without necessarily meeting its learning goals.

Comparison of the AI-aided and human-only pairs

Both pairs started from the same data and shared setup but took different directions. The human-only pair stayed with the existing data. It described each expression by interpretable features, selected the most informative ones with mRMR, compared training and evaluation data with Jensen–Shannon divergence, and explored the result in a UMAP projection with linked histograms. The AI-aided pair began similarly. The AI-group then proposed a different question, namely, does a correct answer survive if the expression is rewritten without changing its value? This exposed the role of variable names and term order, which none of the available features could capture.

The findings were complementary. Both pairs found the rare group of three-variable expressions that fails about half the time. Only the human-only pair established that most other failures stay mixed with correct predictions. Only the AI-aided pair showed that equivalent rewrites break most correct answers.

The visualization designs differed less than expected. The AI defaulted to simple bar charts and needed clear instructions before it produced more informative designs. The AI-aided pair moved faster and tested more conditions, but it had to verify AI suggestions that went further than the evidence. The human-only pair covered less ground, but understood each step as it was built.

Conclusion

Our main takeaway is that AI makes completing the task easy, but understanding the result still requires time and deliberate effort. Given more time, a full understanding of the generated code would be entirely feasible, and the AI itself could even help with this by explaining its own output. The real limitation is therefore not the tool but how we choose to use it under time pressure, and how assignments are assessed.


## Phase 2

Mykyta Cherniak, k12235884  
Eugenio Maggiolini, k12445546

### Introduction

In Phase II, we used AI to investigate the internal mechanisms of NeuReduce. The results from Phase I motivated our research questions: why do mathematically equivalent expressions sometimes lead to different predictions, and why does the model generate variable names that are absent from its input? Unlike the black-box analysis in Phase I, this required working with internal representations, attention and interventions on the model itself. We directed the investigation through these questions, requested follow-up experiments and used AI to assist with their design and implementation.

### Efficiency and breadth of the investigation

The main advantage of AI was that it allowed us to explore several analytical directions within the available time. Extracting intermediate activations, comparing representations, implementing activation patching and testing steering directions would otherwise have required considerably more implementation effort. AI also helped develop exploratory visualizations that connected internal measurements with individual expressions and their predictions. This made it easier to formulate new questions based on the results of previous experiments.

However, the ability to generate many experiments quickly did not mean that all of them were equally informative. We had to narrow the investigation to questions for which meaningful comparisons and controls could be established. In this respect, deciding what to investigate and what evidence would be sufficient became at least as important as producing the code.

### From working code to reliable scientific results

A particularly important lesson from Phase II was that code can run successfully and produce convincing visualizations while still supporting an incorrect conclusion. For example, an initial analysis of term reordering suggested a cosine-similarity difference of approximately 0.40. A subsequent audit revealed that the comparison mixed different source expressions. After using matched expressions and additional controls, the difference was approximately 0.10. The qualitative finding survived, but its original magnitude did not.

Another example concerned a steering direction that appeared to encode the role of a variable. Further tests showed that it also carried information about the particular letter from which it had been derived. We pursued additional interventions across different letters and adopted a letter-averaged direction instead. These experiments provided stronger evidence for a role-related interpretation, without establishing the complete mechanism responsible for variable binding.

These examples showed us that the difficulty of AI-assisted research lies not only in understanding generated code, as the Phase I reflection describes, but also in evaluating whether the experimental design actually supports the proposed interpretation. A plausible explanation or a visually clear result cannot substitute for an appropriate control experiment.

### Human direction and the role of AI

Our workflow involved an initial exploratory investigation, followed by validation and an independent AI-assisted audit. Rather than asking later agents simply to extend previous work, we explicitly requested that they challenge earlier findings, reproduce important measurements and identify possible confounding factors. We used the resulting evidence to decide which interpretations to retain, revise or abandon.

This approach was useful because different AI agents could identify weaknesses in earlier implementations. Nevertheless, agreement between agents is not itself scientific validation. What matters is whether the revised experiments use appropriate controls, whether the measurements can be reproduced and whether the conclusions follow from the evidence. In particular, we learned to distinguish next-character prediction from complete-expression correctness, and associations in attention or representation space from evidence obtained through interventions.

### Comparison of the AI-aided and human-only pairs

Both pairs investigated the variable-renaming failures identified in Phase I. The human-only pair focused on the distribution of hallucinated variable names, decoder cross-attention and targeted head ablation. The AI-aided pair explored a broader range of internal representations and interventions, including representation similarity, activation patching and steering. The results were complementary: the head-ablation experiments provided evidence for the importance of copying mechanisms, while the representation and patching experiments examined how the information available to the decoder contributes to failures.

AI made it feasible to explore more alternative mechanisms and implement additional controls, but this breadth also created more results to understand and verify. The human-only investigation followed a more focused sequence of experiments. The difference between the two approaches was therefore not simply the amount of work completed, but also how the analytical effort was distributed. Since the pairs investigated different questions using different methods, this comparison should not be interpreted as a controlled measurement of AI's effect on productivity.

### Conclusion

The experience across both phases suggests that AI is particularly valuable for accelerating implementation and expanding the space of possible investigations. Its limitations become more apparent when the task requires scientific interpretation rather than merely a working implementation. We found it useful to provide AI with the actual model, data and prior results, to request explicit experimental controls and to preserve negative results and corrected interpretations. We also learned to document reproducibility limitations rather than assume that all historical experiments can be reconstructed.

Our main takeaway is that AI can make sophisticated experiments considerably easier to conduct, but it does not remove the need for human research direction, methodological understanding and critical evaluation. The time saved on implementation is most valuable when it is reinvested in testing assumptions and improving the reliability of the conclusions.
