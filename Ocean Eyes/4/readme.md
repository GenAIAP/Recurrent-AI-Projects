<img width="2327" height="663" alt="image" src="https://github.com/user-attachments/assets/35238f6f-3a3f-4600-85fb-e78672e2b0fb" />
I named this model Ocean Eyes because it's my favourite song and I can't think of a good name :).
Here is my journey into making this model

--Inspiration--
As my goal is to replace the transformer to a better alternative in the short run and in the long run, achieve AGI, a creative AGI.
As a step to transformer AND AGI, I addressed the issues of transformer to make it more efficient and more human-like.
Transformer issues I tackled:
-
- quadratic compute cost and large KV cache.
- Thinking and communication using the same thing - not much of an issue but I don't like it.
- Pure Next Token Prediction - similar, it's just predicting the next token not what it's actually intending to say. Imagine doing Maths purely causal and using a pen.
- No Adaptive Computation Time.

I noticed that RNNs could fix all of the above, but it comes with memory loss. So... why not an RNN with memory bank?
The main flow of the model is [Sensory Encoder (tokens, and memory in smart chunks)] -> [Gated TRM thinking loop with JEPA contrastive loss] -> [Decoder]

JEPA
-
My previous implementations of JEPA often result in worse model performance, probably because of the averaging nature of JEPA. Gemini implemented contrastive loss instead
of MSE where it has to choose the correct latent vector out of the given 300 or so, instead of predicting the exact latent vector of the target encoder.

Tiny Recursive Model
-
It's kind of both TRM and HRM. TRM core for reasoning while the two systems for separation of speaking and thinking. As of right now, the model has fixed thinking tick of 4
and no Adaptive Computation Time but the model does get smarter on 6 ticks(out of the training horizon) and especially after it well developed language.

(I don't have much pytorch coding experience but quite a bit in AI, so Gemini Argon initially, then Neon, is the main driver and coder while I am the architect.)
