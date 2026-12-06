"""Shared output format for every ABSA method, so results can be compared and merged.

One row per (review, aspect):
  polarity  praise / complaint / neutral  -> how the player feels about it
  feature   -1 .. +1                      -> what the game is like on that aspect

For AXIS aspects the feature is descriptive (easy..hard), independent of polarity.
For all other aspects it is quality (terrible..excellent).
"""

ASPECTS = ["story", "gameplay", "difficulty", "graphics", "audio", "controls",
           "content", "performance", "price", "multiplayer", "atmosphere"]

AXIS = {"difficulty": ("easy", "hard"), "content": ("short / little", "long / a lot")}

POLARITY = {"praise": 1, "complaint": -1, "neutral": 0}
FEATURE_VALUES = [-1, -0.5, 0, 0.5, 1]
