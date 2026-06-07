import torch
import torch.nn as nn
import seaborn as sns

def random_embeddings(num_embeddings, embedding_dim):
    for _ in range(num_embeddings):
        yield torch.rand(embedding_dim)

def positional_embdeddings(tokens):
    for i, token in enumerate(tokens):
        if token// 2 == 0:
            yield torch.sin(torch.tensor(token, dtype=torch.float32))
        else:
            yield torch.cos(torch.tensor(token, dtype=torch.float32))

class SimpleAttention(nn.Module):
    def __init__(self, embeddings_dim):
        super(SimpleAttention, self).__init__()
        self.query = nn.Linear(embeddings_dim, embeddings_dim)
        self.key = nn.Linear(embeddings_dim, embeddings_dim)
        self.value = nn.Linear(embeddings_dim, embeddings_dim)
        self.softmax = nn.Softmax(dim=-1)
        self.attention_shape = None
        self.values_shape = None
    def forward(self, x):
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)
        self.values_shape = V.shape
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / (Q.size(-1) ** 0.5)
        attention_weights = self.softmax(attention_scores)
        self.attention_shape = attention_weights.shape
        sns.heatmap(attention_weights[0].cpu().detach().numpy(), cmap="viridis")
        output = torch.matmul(attention_weights, V)
        return output
    def initalize_embeddings(self, sentence_length, embedding_dim):
        random_embs = list(random_embeddings(sentence_length, embedding_dim))
        pos_embs = list(positional_embdeddings(range(sentence_length)))
        return [random_emb + pos_emb for random_emb, pos_emb in zip(random_embs, pos_embs)]
# Example usage
if __name__ == "__main__":
    sentence_length = 5
    embedding_dim = 8
    attention_layer = SimpleAttention(embedding_dim)
    embeddings = attention_layer.initalize_embeddings(sentence_length, embedding_dim)
    input_tensor = torch.stack(embeddings).unsqueeze(0)
    output = attention_layer(input_tensor)
    print("Input shape:", input_tensor.shape)
    print("Input:", input_tensor)
    print("attention shape:", attention_layer.attention_shape)
    print("values shape:", attention_layer.values_shape)
    print("Output shape:", output.shape)
    print("Output:", output)