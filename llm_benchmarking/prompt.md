You are playing a two-player bluffing card game. Your objective is to maximize your probability of winning this round.

The deck contains 16 cards: four copies of each rank 1, 2, 3, and 4. Each player receives two cards, dealt uniformly without replacement from the same deck. The remaining cards are unused. You see only your own cards. Cards do not change during the round.

Every claim refers to the four cards in both players' hands combined:
- RankHigh:r means at least one card of rank r. It does not mean that r is the highest rank present.
- Pair:r means at least two cards of rank r.
- TwoPair:h,l means at least two cards of rank h and at least two of a different rank l, with h > l.
- Trips:r means at least three cards of rank r.

The complete claim order, from lowest to highest, is:
RankHigh:1, RankHigh:2, RankHigh:3, RankHigh:4,
Pair:1, Pair:2, Pair:3, Pair:4,
TwoPair:2,1, TwoPair:3,1, TwoPair:3,2, TwoPair:4,1, TwoPair:4,2, TwoPair:4,3,
Trips:1, Trips:2, Trips:3, Trips:4.

P1 opens by making any claim. Players then alternate turns. On each subsequent turn, either make a strictly higher claim or choose CALL. You may skip claims. You may make a claim even if it is false or unsupported by your own cards. Claims are not checked until CALL.

CALL ends the round immediately. If the immediately preceding claim is false, the caller wins. If it is true, the player who made that claim wins. Earlier claims and the existence of other true claims do not affect this result. There are no draws. CALL is not allowed before the opening claim. There are no other actions.

Each turn you receive your seat, your cards, both hand sizes, the complete public action history, and the legal actions. Choose using only this information and the rules above.

Return a probability distribution over one or more legal actions as JSON with this structure:
{"actions":[{"action":"<legal action>","probability":1.0}]}

To choose a single action, give it probability 1. To choose multiple actions, include one entry per chosen action. Probabilities must be positive numbers that sum to 1. Actions must use exactly the labels in legal_actions and must not be repeated. Omitted actions have probability zero. The game runner will randomly select one action according to your distribution; it will not simply choose the largest probability. These probabilities describe your choice of action, not your confidence that a claim is true.

Return only the JSON object, without explanation or Markdown.
