
import torch
import torch.nn as nn
from usta_self_attention import  ustaSelfAttention
from usta_casual_attention import UstaCasualSelfAttention
from usta_multi_head_attention import UstaMultiHeadAttention
from usta_decoder_block import UstaDecoderBlock
from usta_embeding import Usta_Embedding





class usta_model(nn.Module):
  def __init__(self,vocab_size,embedding_dim,num_heads,context_length,num_layers):
    super().__init__()
    self.embedding=Usta_Embedding(vocab_size, embedding_dim, context_length)
    self.layers=nn.Sequential(
      *[UstaDecoderBlock(embedding_dim,num_heads,context_length) for _ in range(num_layers)]
    )
    self.lm_head=nn.Linear(embedding_dim,vocab_size)

  def forward(self,x):
    x = self.embedding(x)
    x = self.layers(x)
    x = self.lm_head(x)
    return x


  def generate(self,x:torch.Tensor,max_new_tokens:int):  # top_k, top_p, tempature
    tokens=x.detach().cpu().numpy().tolist()

    for _ in range(max_new_tokens):
      out=self.forward(x)
      probs=torch.softmax(out[-1],dim=-1)
      _,max_index=torch.max(probs,dim=-1)
      tokens.append(max_index.item())
      if max_index == 59 or len(tokens) > 32: #<eos> and max context length
        break

      x=torch.tensor(tokens)

    return tokens
