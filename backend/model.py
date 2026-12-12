
import torch
import torch.nn as nn


class LandmarkCNNViT(nn.Module):
    """
    Landmark-based CNN + Vision Transformer for ISL recognition.

    Input:
        pose:  [batch, 32, 33, 5]
        hands: [batch, 32, 2, 21, 3]

    Output:
        Class logits: [batch, number_of_classes]
    """

    def __init__(
        self,
        num_classes=49,
        hidden_dim=128,
        num_heads=4,
        num_transformer_layers=2,
        dropout=0.2,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.hidden_dim = hidden_dim

        # Pose per frame: 33 landmarks * 5 features = 165.
        self.pose_cnn = nn.Sequential(
            nn.Conv1d(
                in_channels=165,
                out_channels=128,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Conv1d(
                in_channels=128,
                out_channels=hidden_dim,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )

        # Both hands per frame: 2 * 21 * 3 = 126.
        self.hand_cnn = nn.Sequential(
            nn.Conv1d(
                in_channels=126,
                out_channels=128,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Conv1d(
                in_channels=128,
                out_channels=hidden_dim,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )

        # Learn to combine pose and hand features.
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Learnable temporal position embeddings for 32 frames.
        self.position_embedding = nn.Parameter(
            torch.zeros(1, 32, hidden_dim)
        )
        nn.init.trunc_normal_(
            self.position_embedding,
            std=0.02,
        )

        # Transformer learns relationships between frames.
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_transformer_layers,
        )

        self.final_norm = nn.LayerNorm(hidden_dim)

        # Final classification head.
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, pose, hands):
        """
        pose:  [B, T, 33, 5]
        hands: [B, T, 2, 21, 3]
        """

        batch_size, num_frames = pose.shape[:2]

        # Flatten landmarks within each frame.
        pose = pose.reshape(batch_size, num_frames, -1)
        hands = hands.reshape(batch_size, num_frames, -1)

        # Conv1d expects [B, channels, time].
        pose = pose.transpose(1, 2)
        hands = hands.transpose(1, 2)

        pose_features = self.pose_cnn(pose)
        hand_features = self.hand_cnn(hands)

        # Return to [B, time, features].
        pose_features = pose_features.transpose(1, 2)
        hand_features = hand_features.transpose(1, 2)

        # Fuse the two feature streams.
        features = torch.cat(
            [pose_features, hand_features],
            dim=-1,
        )
        features = self.fusion(features)

        # Add temporal position information.
        features = features + self.position_embedding[
            :, :num_frames, :
        ]

        # Learn temporal relationships.
        features = self.transformer(features)

        # Aggregate all frame features.
        features = self.final_norm(features.mean(dim=1))

        return self.classifier(features)


if __name__ == "__main__":
    model = LandmarkCNNViT(num_classes=49)

    pose = torch.randn(2, 32, 33, 5)
    hands = torch.randn(2, 32, 2, 21, 3)

    logits = model(pose, hands)

    print("Model test successful")
    print("Pose input shape :", tuple(pose.shape))
    print("Hands input shape:", tuple(hands.shape))
    print("Output shape     :", tuple(logits.shape))
    print("Parameters       :", sum(p.numel() for p in model.parameters()))
