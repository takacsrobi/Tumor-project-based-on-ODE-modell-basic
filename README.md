# A Neural Network Surrogate for a Tumor Growth Simulator

## Abstract

Computational optimization of chemotherapy dosing schedules requires predicting how tumor volume changes over time for each candidate schedule. This project builds on two studies by Dömény et al. on chemotherapy optimization using a genetic algorithm [1] and NSGA-II and the epsilon-constraint method [2].

To accelerate the evaluation of candidate schedules, we trained a neural network to predict the entire 105-day tumor volume trajectory in a single forward pass from individual model parameters and the complete dosing schedule. We implemented the four-state tumor growth model used in both studies to generate the training data. Across the 12 reference trajectories provided by our supervisor, the simulator’s maximum daily relative error was below **0.08%**.

We trained the networks on **50,000 synthetic examples**. Among the models evaluated on 1,000 validation cases, the original model with GELU activation achieved the lowest mean absolute percentage error (MAPE) at **5.20%**. We also assessed whether tumor volume remained below 2,000 mm³ throughout treatment. The neural network and the simulator agreed on this classification in **99.5%** of cases.

When evaluating one case at a time, the trained network achieved an approximately **1,800-fold speedup** over the simulator running with strict numerical tolerances. This figure represents an upper-bound estimate for the settings evaluated.

These results suggest that the neural network could support rapid preliminary comparisons of chemotherapy dosing schedules. The selected schedules still require verification with the original mathematical simulator.

## References

[1] M. F. Dömény, M. Puskás, L. Kovács, and D. A. Drexler,  
**[In silico chemotherapy optimization with genetic algorithm](https://www.researchgate.net/publication/371919240_In_silico_chemotherapy_optimization_with_genetic_algorithm)**  
*2023 IEEE 17th International Symposium on Applied Computational Intelligence and Informatics (SACI)*, pp. 97–102, 2023.  
DOI: [10.1109/SACI58269.2023.10158619](https://doi.org/10.1109/SACI58269.2023.10158619)

[2] M. F. Dömény, M. Puskás, L. Kovács, and D. A. Drexler,  
**[Multi-Objective Chemotherapy Optimization Using NSGA-II and Epsilon-Constraint Method](https://www.researchgate.net/publication/385582134_Multi-Objective_Chemotherapy_Optimization_Using_NSGA-II_and_Epsilon-Constraint_Method)**  
*2024 IEEE 22nd Jubilee International Symposium on Intelligent Systems and Informatics (SISY)*, pp. 179–184, 2024.  
DOI: [10.1109/SISY62279.2024.10737606](https://doi.org/10.1109/SISY62279.2024.10737606)
