# Ask, Verify, Teach: Deep RL
Partner 1: (Juhanara Saluta, 2023-0167, Antigravity (Claude)) ·  Partner 2: (Rene Jr. Estrella, 2023-3418, Antigravity (Claude)) ·  Partner 3 (group of 3 only): N/A

## Warm-up (each partner, before comparing)
Partner 1: W1 It learns from interaction and feedback. · W2 I don't have any idea. · W3 Take a longer path to the middle. Better be safe than sorry.
Partner 2: W1 Instead of being told the right answer, an RL agent gets a reward after taking an action. · W2 I don't have any idea about this. · W3 For me, I want to take the longer middle path since I don't want to take a risky move and I want to make sure that I won't slip.

## Station A (Partner 1)
Explore:
- A1: First reached the trophy at episode 7 (104 steps, return −16.5, 1 of the last 7 episodes, ε = 0.30). Reached the trophy in 10 of the last 10 by episode 22 (30 steps, return 5.3, ε = 0.10). Final route: 30 steps.
- A2: Trajectory: S₀, A₀, R₁, S₁, A₁, R₂, S₂, A₂, R₃, S₃, A₃, R₄, S₄, A₄, R₅, S₅ · Total reward: 16
- A3: γ = 0.8: G(snack) = 2 × γ⁰ = 2.00, G(feast) = 10 × γ⁹ = 10 × 0.134 = 1.34 → Snack now. γ = 0.9: G(snack) = 2.00, G(feast) = 10 × 0.387 = 3.87 → Feast later. Switch where 2 = 10·γ⁹, at γ ≈ 0.836.

Verify:
- Prompt 1 (Markov property + γ analogy): ✅ The analogy matches slide 8: at γ = 0.8 the agent takes the snack (2.00 > 1.34), at γ = 0.9 it waits for the feast (3.87 > 2.00), so γ close to 1 = far-sighted, as slide 7 says.
- Prompt 2 (G₀ calculation): ✅ All calculations are correct and match the deck: 0 + 0.9 + 4.05 + 0 + 6.561 = 11.511.
- Prompt 3 (why ε went down): ✅ Slide 5 says: "Under the hood this is tabular Q-learning with ε-greedy exploration; ε shrinks over time so it explores less as it learns." This matches the demo: ε went from 0.30 to 0.10 while the route went from 104 to 30 steps and success went to 10 of the last 10.
- Slide 5 robot vs trial and error: ❓ The AI's answer did not make a claim about trial and error, so there was nothing to check against slide 5.

Summary (3 bullets):
- An RL agent isn't told the right answer. It learns from interaction and the rewards it gets. On slide 5 the robot first reached the trophy at episode 7 after 104 steps, and by episode 22 it reached it 10 of the last 10 times in only 30 steps.
- The Markov property means what happens next depends only on the current state and action, not on the whole history. In a grid, the robot's cell is enough, but one Pong frame isn't because you can't tell which way the ball is going.
- γ decides how much future rewards count. On slide 8, at γ = 0.8 the snack wins (2.00 vs 1.34), but at γ = 0.9 the feast wins (3.87 vs 2.00). The switch is around γ ≈ 0.836.

Quiz question for Partner 2 (answer at the bottom of this file): At γ = 0.8, does the agent on slide 8 choose Snack now or Feast later?

## Station B (Partner 2)
Explore:
- B1: Deterministic π(s₅) = Right, 100 samples → Right 100, Up 0, Left 0, Down 0. Stochastic π(Right∣s₅) = 0.70, 100 samples, run 1 → Right 71, Up 29. Run 2 (after Reset counts) → Right 70, Up 30.
- B2: At 0.50: two arrows of the same size, Right labelled 0.50 and Up labelled 0.50 (π(Right∣s₅) = π(Up∣s₅) = 0.50). Neither direction is favored. At 1.00: only the Right arrow is left, labelled 1.00. The Up arrow disappears (π(Up∣s₅) = 0.00), so the grid looks the same as the deterministic policy. (Extra, at 0.05: the Up arrow, 0.95, is long and bright and the Right arrow, 0.05, is thin and faint.)
- B3: Cell next to the trophy: −1. Start cell: −7. −8 means: The −8 cell is a dead end. It takes 4 steps to reach it, while the trophy takes 7 steps to reach. The value is negative because of the expected discounted return formula.

Verify:
- Prompt 1 (V vs Q): ✅ Verified against Slide 12 (definitions of Vπ(s) and Qπ(s, a), plus the note that Q lets an agent pick actions without a model), Slide 13 (transition probabilities P(s′∣s, a) belong to model-based RL), and a calculator check of the corridor example (0.9 × 10 = 9; 0.9 × 9 = 8.1).
- Prompt 2 (100 samples at π(Right∣s₅) = 0.7): ✅ Verified with my B1 demo runs (Run 1: 71 Right / 29 Up; Run 2: 70 Right / 30 Up) and calculator (100 × 0.7 = 70). Both runs landed near 70, showing random sampling averages about 70 and can hit 70, but isn't guaranteed to. The 8.7% exact-70 probability couldn't be checked on a basic calculator (❓).
- Prompt 3 (−8 cell in the Slide 12 maze): ✅ Verified on Slide 12: counting from the −8 cell to the trophy takes 8 steps (at −1 per step, −1 × 8 = −8), which matches the slide note that each cell's value is minus the number of steps to the trophy. Also checked γ = 1 with a calculator (with γ = 0.9, 2 steps would give −1 + 0.9 × (−1) = −1.9 instead of −2).
- B3 Explore correction (after verifying on Slide 12): −8 means the cell is 8 steps away from the trophy, with each step costing −1.

Summary (3 bullets):
- Deterministic vs. stochastic policies (Slides 10–11): A deterministic policy always picks the same action in a given state (a = π(s)). A stochastic policy assigns probabilities to actions (π(a | s)) and samples randomly, so repeated runs land near the expected split but can vary.
- V vs. Q value functions (Slide 12): V(s) measures the expected future return starting from state s, while Q(s, a) measures the expected return if you take action a in state s first. Because Q already scores each action directly, an agent with Q can pick the best move without knowing the environment's transition probabilities, while an agent with only V cannot.
- Model-based vs. model-free RL (Slide 13): A model-based agent knows or learns the environment's transition probabilities P(s' | s, a) and reward model R(s, a) so it can plan ahead. A model-free agent does not use P or R and instead learns directly from trial-and-error experience tuples (s, a, r, s').

Quiz question for Partner 1 (answer at the bottom of this file): If a model-free agent already knows the state value Vπ(s) for every square on the grid, why can't it use Vπ(s) alone to choose its next action, and what value function does it need instead?

## Station C (Partner 1)
Explore:
- C1: From s₈, Right: 90% → s₉ (r = 10) · 5.0% → s₅ (r = 0) · 5.0% → s₇ (r = 0). 100 tries: 93 went as intended, 7 slipped, average reward 9.30. From s₃, Right: 90% → wall, stay in s₃ (r = −1) · 5.0% → s₆ (r = 0) · 5.0% → s₂ (r = 0). 100 tries: 91 went as intended, 9 slipped, average reward −0.91. It's negative because the agent hit the wall on 91 of 100 tries and lost 1 point each time; the other 9 moves earned 0, so the average was −0.91.
- C2: s₈ action values: Right 9.00 [0.9×(10+0.9×0) s₉ + 0.05×(0+0.9×0) s₅ + 0.05×(0+0.9×0) s₇] · Up 0.50 [0.9×(0+0.9×0) s₅ + 0.05×(0+0.9×0) s₇ + 0.05×(10+0.9×0) s₉] · Left 0.50 [0.9×(0+0.9×0) s₇ + 0.05×(0+0.9×0) s₅ + 0.05×(10+0.9×0) s₉] · Down −0.57 [0.9×(−1+0.9×0) wall + 0.033×(0+0.9×0) s₅ + 0.033×(0+0.9×0) s₇ + 0.033×(10+0.9×0) s₉]
- C3: γ = 0.9, slip 10%: V(s₁) = 6.96, V(s₅) = 8.68, V(s₈) = 9.78 · With s₆ cliff: V(s₃) = 4.67, arrow in s₃ = Left

Verify:
- Prompt 1 (Q(s₈, a) with all V = 0): ✅ All four values match C2 / slide 18: Right 9.00, Up 0.50, Left 0.50, Down −0.57. Calculator: −0.9 + 0.0333 × 10 = −0.567.
- Prompt 2 (cliff explanation): ✅ Matches C3: with the cliff on, the arrow in s₃ is Left and V(s₃) = 4.67.
- Q(s₃, Down) on slide 19 with cliff on = −8.370 vs AI prediction (−9 + 0.09 × V(s₂), V(s₂) = 7.00): ✅ Recalculated: 0.09 × 7.00 = 0.63, and −9 + 0.63 = −8.37, which matches Q(s₃, Down) = −8.370 on slide 19.
- Prompt 3 (why s₉ uses 0.9×0): ✅ Slide 18 computes the intended outcome as 0.9 × (10 + 0.9 × 0.0) = 9.0, so +10 is the reward and the future value used is 0. If 10 were also used as the future value, Right would be 0.9 × 19 = 17.1, not the 9.00 shown. (The slide's box still labels it "Future Value: 10", but the math uses 0.)

Summary (3 bullets):
- The grid is slippery: an action goes as intended 90% of the time, and the other 10% is split among the other neighbouring squares. From s₈, Right worked 93 of 100 times. From s₃, Right hits the wall, so the average reward was −0.91.
- The Bellman equation scores an action by adding up probability × (reward + γ × value of the next square). With all V = 0 on slide 18, Q(s₈, Right) = 9.00 but Q(s₈, Down) = −0.57 because it mostly hits the wall.
- Value iteration repeats these updates until the values stop changing, and the optimal policy π* picks the best action in each square. With s₆ as a cliff on slide 19, s₃ switches to Left because Q(s₃, Left) = 4.666 and Q(s₃, Down) = −8.370.

Quiz question for Partner 2 (answer at the bottom of this file): On slide 19 with "s₆ is a cliff" ticked, which way does the arrow in s₃ point?

## Station D (Partner 2)
Explore:
- D1: Greedy policy: s₁ → Left (0.5), s₂ → Right (0.8), s₃ → tie (Left 0.0 / Right 0.0), s₄ → Left (1.0). Tie state: s₃.
- D2: Grid side 100 (100 × 100): 10,000 states × 4 actions = 40,000 Q-values (156.3 KB as 32-bit floats). Screen pixels 84 × 84 (256 grey levels): 256^7056 ≈ 10^16,992 possible states (more than the ~10^80 atoms in the observable universe).
- D3: Single number (V(s) = 7.3): Value Network / Q-Network ("critic"). Probability per action (π(a | s): Left 0.1, Right 0.7, Jump 0.2): Policy Network ("actor").
- D4: Actor-Critic algorithms that light up: PPO, DDPG, SAC.

Verify:
- Prompt 1 (DQN discrete actions, replay/target networks, REINFORCE variance): ✅ Checked Slides 26 and 27 and the core points all match. Slide 26 confirms value-based methods pick actions with argmax Q and are restricted to discrete action spaces, while REINFORCE updates from the full episodic return (Gt) and has very high variance. Slide 27 confirms DQN uses Experience Replay and Target Networks to stabilize training (the extra explanation of how they work goes beyond the table summary, so I kept that in mind).
- Prompt 2 (84 × 84 grayscale images as a power of 10): ✅ Verified with both a calculator and Slide 23. Calculating 84 × 84 gives 7,056 pixels, and 7,056 × log10(256) = 16,992.54, giving 3.48 × 10^16,992 (matching the 10^16,992 power of 10 shown on Slide 23).
- Prompt 3 (Robot arm algorithm choice): ✅ Checked Slides 26 and 27 and the reasoning matches the tables. Slide 26 confirms DQN only handles discrete actions, and Slide 27 literally lists "operating a robotic arm" under DDPG and calls SAC "state-of-the-art for continuous robotics and locomotion tasks," while noting REINFORCE is rarely used alone due to high variance.

Summary (3 bullets):
- Q-tables vs. pixels (Slides 22–23): Q-tables work fine for small grids like 100 × 100 because storing 40,000 values is easy for a computer. However, on an 84 × 84 pixel screen, there are 256^7056 ≈ 10^16,992 possible states, which is way too big to ever fit in a table.
- Neural networks, Actor and Critic (Slide 24): Deep RL replaces giant lookup tables with neural networks that estimate values and actions from raw inputs. In an Actor-Critic setup, the Actor (Policy Network) outputs action probabilities π(a | s) to pick moves, while the Critic (Value Network) outputs a single value score V(s) to judge how good the current state is.
- Three DRL algorithm families (Slides 26–27): Deep RL algorithms fall into three main families. Value-Based methods like DQN work well for discrete actions, while Policy-Based methods like REINFORCE handle continuous actions but suffer from high variance. Actor-Critic algorithms like PPO, DDPG, and SAC combine both approaches to give stable performance for robotics and continuous control.

Quiz question for Partner 1 (answer at the bottom of this file): In a Deep RL Actor-Critic setup, what does the Actor network output versus what the Critic network outputs?

## Teach-backs
- Station A (taught by Partner 1): claim checked: "On slide 5 the robot first reached the trophy at episode 7 after 104 steps, and by episode 22 it reached it 10 of the last 10 times in only 30 steps." · slide 5 · ✅ · listener initials RJE · quiz answer: Snack now · right
- Station B (taught by Partner 2): claim checked: "Model-based vs. model-free RL: A model-based agent knows or learns the environment's transition probabilities P(s' | s, a) and reward model R(s, a) so it can plan ahead. A model-free agent does not use P or R and instead learns directly from trial-and-error experience tuples (s, a, r, s')." · slide 13 · ✅ · listener initials JMS · quiz answer: Without a model, the agent doesn't know which state each action leads to, so it needs the action-value function Qπ(s, a). · right
- Station C (taught by Partner 1): claim checked: "The Bellman equation scores an action by adding up probability × (reward + γ × value of the next square). With all V = 0 on slide 18, Q(s₈, Right) = 9.00 but Q(s₈, Down) = −0.57 because it mostly hits the wall." · slides 17–18 · ✅ · listener initials RJE · quiz answer: Left · right
- Station D (taught by Partner 2): claim checked: "Three DRL algorithm families: Deep RL algorithms fall into three main families. Value-Based methods like DQN work well for discrete actions, while Policy-Based methods like REINFORCE handle continuous actions but suffer from high variance. Actor-Critic algorithms like PPO, DDPG, and SAC combine both approaches to give stable performance for robotics and continuous control." · slides 26–27 · ✅ · listener initials JMS · quiz answer: The Actor outputs action probabilities, and the Critic outputs a single number V(s) estimating the value of the current state. · right

## Catch the AI
Prompt: In a 3×3 Grid World (s₁ to s₉ in rows), s₉ is the goal (+10, episode ends), γ = 0.9, and all V values are currently 0. Compute Q(s₈, Right), Q(s₈, Up), Q(s₈, Left), and Q(s₈, Down). · What the AI said: Assumed deterministic moves, zero reward for non-goal moves, and no penalty for hitting the boundary, giving Q(s₈, Right) = 10, Q(s₈, Up) = 0, Q(s₈, Left) = 0, and Q(s₈, Down) = 0. · Why it's wrong (slide and numbers): In the deck's Grid World (Slides 16 and 18), moves only succeed 90% of the time, the other 10% is split equally among the other neighbouring squares, and hitting the boundary gives −1 and stays. Slide 18 shows the actual values: Q(s₈, Right) = 9.00 (0.9×10 + 0.05×0 + 0.05×0), Q(s₈, Up) = 0.50 (0.05×10 from slipping into s₉), Q(s₈, Left) = 0.50 (0.05×10), and Q(s₈, Down) = −0.57 (0.9×(−1) + 0.033×10).

## Exit ticket (each partner alone, no AI)
Partner 1: E1 State (Sₜ), Action (Aₜ), Reward (Rₜ₊₁), and Transition Probabilities; the reward is the agent's only learning signal. · E2 Less: 10 × 0.9³ = 10 × 0.729 = 7.29, which is less than +8 right now. · E3 Because of the 10% slip chance, walking past s₆ risks accidentally falling into the −10 cliff, so the longer path through s₂ gives a higher expected return. · E4 There are way too many pixel states (256^7056 ≈ 10^16,992 for 84×84 grayscale) to store in a table, so a neural network (like a DQN / value or policy network) replaces it.
Partner 2: E1 State, Action, Reward, and Transition Probabilities; the reward (Rₜ₊₁) is the only signal guiding the agent's learning. · E2 Worth less than +8 right now, because 10 × 0.9 × 0.9 × 0.9 = 10 × 0.729 = 7.29 < 8. · E3 Even though the cliff path is shorter, the 10% slip probability makes stepping next to s₆ (−10) too risky, so the safer middle route has a better expected value. · E4 An Atari screen has too many possible pixel combinations (~10^16,992) to fit in a Q-table, so Deep RL replaces the table with a neural network that estimates Q-values or policies from raw pixels.

## Quiz answers
- Station A (Partner 1's question): Snack now, because G(snack) = 2.00 > G(feast) = 1.34 (slide 8).
- Station B (Partner 2's question): Vπ(s) only scores states, not actions, so without a transition model P(s' | s, a) the agent doesn't know which state each action leads to. It needs the action-value function Qπ(s, a) instead, which scores each state-action pair directly (Slides 12–13).
- Station C (Partner 1's question): Left, because Q(s₃, Left) = 4.666 is higher than Q(s₃, Down) = −8.370 (slide 19, cliff on).
- Station D (Partner 2's question): The Actor (Policy Network) outputs action probabilities π(a | s), while the Critic (Value Network) outputs a single number V(s) estimating the value of the current state (Slide 24).
