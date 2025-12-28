import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import io

# Set page config
st.set_page_config(page_title="ViT CIFAR-10 Classifier", layout="wide")

# Device configuration
device = "cuda" if torch.cuda.is_available() else "cpu"

# Model hyperparameters
IMAGE_SIZE = 32
PATCH_SIZE = 4
CHANNELS = 3
EMBED_DIM = 256
NUM_HEADS = 16
DEPTH = 6
MLP_DIM = 512
DROP_RATE = 0.1

# CIFAR-10 classes
CLASSES = [
    "Airplane",
    "Automobile",
    "Bird",
    "Cat",
    "Deer",
    "Dog",
    "Frog",
    "Horse",
    "Ship",
    "Truck",
]


class PatchEmbedding(nn.Module):
    def __init__(self, img_size, patch_size, in_channels, embed_dim):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        num_patches = (img_size // patch_size) ** 2
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim))

    def forward(self, x):
        B = x.size(0)
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        cls_token = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = x + self.pos_embed
        return x


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features, drop_rate):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop_out = nn.Dropout(drop_rate)

    def forward(self, x):
        x = self.drop_out(F.gelu(self.fc1(x)))
        x = self.drop_out(self.fc2(x))
        return x


class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim, mlp_dim, num_heads, drop_rate):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, drop_rate, batch_first=True
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_dim, drop_rate)

    def forward(self, x, return_attention=False):
        normed = self.norm1(x)
        attn_output, attn_weights = self.attn(normed, normed, normed, need_weights=True)
        x = x + attn_output
        x = x + self.mlp(self.norm2(x))
        if return_attention:
            return x, attn_weights
        return x


class VisionTransformer(nn.Module):
    def __init__(
        self,
        img_size,
        patch_size,
        in_channels,
        num_classes,
        embed_dim,
        depth,
        num_heads,
        mlp_dim,
        drop_rate,
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        # Use nn.Sequential to match the original notebook architecture
        self.encoder = nn.Sequential(
            *[
                TransformerEncoderBlock(embed_dim, mlp_dim, num_heads, drop_rate)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        self.depth = depth

    def forward(self, x, return_attention=False):
        x = self.patch_embed(x)
        attentions = []

        if return_attention:
            # Manually iterate through encoder blocks to capture attention
            for i, block in enumerate(self.encoder):
                x, attn = block(x, return_attention=True)
                attentions.append(attn)
        else:
            x = self.encoder(x)

        x = self.norm(x)
        cls_token = x[:, 0]
        logits = self.head(cls_token)

        if return_attention:
            return logits, attentions
        return logits


@st.cache_resource
def load_model(model_path):
    """Load the trained model"""
    model = VisionTransformer(
        IMAGE_SIZE,
        PATCH_SIZE,
        CHANNELS,
        10,
        EMBED_DIM,
        DEPTH,
        NUM_HEADS,
        MLP_DIM,
        DROP_RATE,
    ).to(device)

    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        return model, None
    except Exception as e:
        return None, str(e)


def preprocess_image(image):
    """Preprocess image for model input"""
    transform = transforms.Compose(
        [
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    return transform(image).unsqueeze(0)


def create_attention_heatmap(image, attention_weights, patch_size=4):
    """Create attention heatmap from the last layer attention weights"""
    # Get attention from the last layer
    attn = attention_weights[
        -1
    ]  # [batch_size, num_heads, num_patches+1, num_patches+1]

    # Remove batch dimension if present
    if attn.dim() == 4:
        attn = attn[0]  # [num_heads, num_patches+1, num_patches+1]

    # Average across all heads
    attn = attn.mean(0)  # [num_patches+1, num_patches+1]

    # Get attention from CLS token (index 0) to all patches (indices 1:)
    attn = attn[0, 1:]  # [num_patches]

    # Reshape to grid
    num_patches_per_side = int(np.sqrt(len(attn)))
    attn = attn.reshape(num_patches_per_side, num_patches_per_side)
    attn = attn.cpu().detach().numpy()

    # Resize attention map to image size
    attn_resized = np.kron(attn, np.ones((patch_size, patch_size)))

    return attn_resized


def plot_prediction_with_heatmap(image, predicted_class, probabilities, attention_map):
    """Create visualization with original image, heatmap overlay, and predictions"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original image
    img_np = image.squeeze().permute(1, 2, 0).cpu().numpy()
    img_np = img_np * 0.5 + 0.5  # Denormalize
    img_np = np.clip(img_np, 0, 1)

    axes[0].imshow(img_np)
    axes[0].set_title("Original Image", fontsize=14, fontweight="bold")
    axes[0].axis("off")

    # Attention heatmap overlay
    axes[1].imshow(img_np)
    im = axes[1].imshow(attention_map, cmap="jet", alpha=0.6)
    axes[1].set_title("Attention Heatmap", fontsize=14, fontweight="bold")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046)

    # Prediction probabilities
    axes[2].barh(CLASSES, probabilities, color="skyblue")
    axes[2].set_xlabel("Probability", fontsize=12)
    axes[2].set_title("Class Probabilities", fontsize=14, fontweight="bold")
    axes[2].set_xlim([0, 1])

    # Highlight predicted class
    max_idx = np.argmax(probabilities)
    axes[2].get_children()[max_idx].set_color("green")

    plt.tight_layout()
    return fig


# Streamlit UI
st.title("🖼️ Vision Transformer - CIFAR-10 Classifier")
st.markdown(
    "Upload an image to classify it using a Vision Transformer model trained on CIFAR-10"
)

# Sidebar
with st.sidebar:
    st.header("ℹ️ About")
    st.write("""
    This app uses a Vision Transformer (ViT) model trained on CIFAR-10 dataset.
    
    **Model Architecture:**
    - Patch Size: 4x4
    - Embedding Dim: 256
    - Transformer Layers: 6
    - Attention Heads: 16
    
    **Classes:**
    """)
    for i, cls in enumerate(CLASSES):
        st.write(f"{i}. {cls}")

    st.markdown("---")
    st.header("⚙️ Model Settings")
    model_path = st.text_input("Model Path", "src/vit_cifar10_model.pth")

# Main content
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📤 Upload Image")
    uploaded_file = st.file_uploader("Choose an image...", type=["png", "jpg", "jpeg"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_container_width=True)

with col2:
    st.subheader("🔮 Prediction Results")

    if uploaded_file is not None:
        # Load model
        with st.spinner("Loading model..."):
            model, error = load_model(model_path)

        if model is None:
            st.error(f"Error loading model: {error}")
            st.info("Please make sure the model file exists and the path is correct.")
        else:
            # Preprocess and predict
            with st.spinner("Making prediction..."):
                input_tensor = preprocess_image(image).to(device)

                with torch.no_grad():
                    logits, attentions = model(input_tensor, return_attention=True)
                    probabilities = F.softmax(logits, dim=1).cpu().numpy()[0]
                    predicted_idx = probabilities.argmax()
                    predicted_class = CLASSES[predicted_idx]
                    confidence = probabilities[predicted_idx]

                # Create attention heatmap
                attention_map = create_attention_heatmap(input_tensor, attentions)

            # Display results
            st.success(f"**Predicted Class:** {predicted_class}")
            st.metric("Confidence", f"{confidence * 100:.2f}%")

            # Show detailed probabilities
            with st.expander("📊 View All Class Probabilities"):
                for i, (cls, prob) in enumerate(zip(CLASSES, probabilities)):
                    st.progress(float(prob), text=f"{cls}: {prob * 100:.2f}%")

# Visualization section
if uploaded_file is not None and model is not None:
    st.markdown("---")
    st.subheader("🎨 Visualization")

    fig = plot_prediction_with_heatmap(
        input_tensor[0], predicted_class, probabilities, attention_map
    )
    st.pyplot(fig)

    st.markdown("""
    **Understanding the Attention Heatmap:**
    - Brighter (warmer) colors indicate regions the model focuses on more
    - The heatmap shows which parts of the image contribute most to the prediction
    - This visualization uses attention weights from the last transformer layer
    """)

# Footer
st.markdown("---")
st.markdown(
    """
<div style='text-align: center'>
    <p>Built with Streamlit • Vision Transformer on CIFAR-10</p>
</div>
""",
    unsafe_allow_html=True,
)
