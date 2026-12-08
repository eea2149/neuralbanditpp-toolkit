# Erol Ayik (UNI): Neural Bandit++ extension

**Course:** Deep Learning for Data Science  
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)

## 1. Summary
I extend NeuralBandit from classifying Forest Cover data to choosing which of 198 tools an LLM agent should call for a user request, using Qwen2.5-1.5B embeddings of the request as the context. I test whether fine tuning the LLM online with LoRA using only the bandit's feedback of yes or no will improve tool selection enough to justify the additional computational cost. I compare this approach against frozen LLM embeddings and with LinUCB, which is another exploration strategy, as well as testing these models under a drift setting where 40 new tools appear half way through the stream. 

## 2. What I changed vs. NeuralBandit
**Input features:** NeuralBandit uses 94 features from the Forest Cover dataset. I instead turn each user request from the ToolE dataset to into a 1,536 degree embedding from the Qwen2.5-1.5B language model. 
**Architecture:** Instead of one small MLP per action, a single shared head scores all 198 tools simultaneously. I added biases and initialized the
output bias to −log(K−1), so that initial reward estimates are near 1/K and the head doesn't saturate.
I used a single fixed configuration instead of the EXP3 committee over 15 configurations.
**Representation learning (main extension):** The LLM encoder itself can be adapted online with LoRA (r = 8, α = 16), trained from the same bandit loss as the head, updated every 4 steps, and additionally an experiment testing updating weights only after a 10k round head warm up.
**Update rule:** The same importance-weighted squared error on the chosen action, but optimized withAdam on mini-batches of 4 interactions instead of SGD after a single example.
**Exploration:** ε-greedy is kept (γ = 0.05) following a grid search. I add LinUCB on PCA-128 features of the same frozen embeddings as a baseline.
**Non-stationarity:** In introduce a new drift experiment: 40 tools are unavailable until round 50k and then appear (unavailable arms are masked).

- What part of NeuralBandit did you modify or add (architecture, exploration, update rule, features, etc.)?
- Which files hold the change?

## 3. Why I expected it to help
The reasoning or intuition behind the change. Cite any paper or idea it comes from.

## 4. Setup and how to run my code
- Python version and dependencies: see `requirements.txt`
- Install:
  ```bash
  pip install -r requirements.txt
  ```
- Run (one command that reproduces your main result):
  ```bash
  python <your_script>.py
  ```
- Random seed(s) used:
- Approximate run time:

## 5. Data
Which dataset(s) did you use, and how did you turn them into a bandit problem (contexts, actions, rewards)?

## 6. Results
| Method | Metric (e.g. cumulative regret, average reward) | Mean ± std over seeds |
|---|---|---|
| NeuralBandit (baseline) | | |
| My Neural Bandit++ | | |

Add a plot (for example a regret curve) and say in one or two sentences what it shows.

## 7. Limitations
Where does your method fail, or what did you not test? Be specific.

## 8. References
Papers, code or tutorials you used.
