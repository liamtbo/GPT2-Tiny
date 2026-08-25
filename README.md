
# GPT2-Tiny Equivalent Model

## Tansformer-based Autoregressive Language Models
This project's objective was to rebuild OpenAI's GPT2 model featured in the landmark 2012 paper [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language-models.pdf). This implementation of GPT2 features a reduced number of parameters, thus "GPT2-Tiny", and modern natural language model techiniques.

## Transformer-based Autoregressive Language Models
This work employs a standard autoregressive transformer model:

![Alt text](figures/autoregressive.png)


## Rotary Position Embeddings (RoPE)
Basic token embeddings provide great word relational information for natural language processing tasks, however, vanilla embeddings and transformer models lacks the abiility to understand token position in sentences. Recent advances in the field revieled the effectiveness of Rotary Position Embeddings (RoPE). Unlike sinusoidal positional encodings where position is added at the input token level, RoPE rotates the key or query itself.

![Alt text](figures/rope.png)

## Multi_Head Grouped Attention Block

Grouped Query Attention (GQA) is increasingly be used in replacement of the standard mulit-head attention. Mult-head attention has a one-to-one relationship between queries and keys, carrying a high parameter count. GQA is able to reduce the total paramater count by partitioning the query heads in G groups where all the queires in a group share the same key/value matrix.

![Alt text](figures/GQA_formula.png)

![Alt text](figures/GQA_architecture.png)

