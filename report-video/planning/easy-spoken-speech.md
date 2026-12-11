# MIAE01 Final Presentation — 38 页英文逐字稿

> 对应：`MIAE01-Final-Presentation-LivingPong-38step-ZH.pptx`，P1–P38。
> 只朗读各 P 标题下英文正文；`/` 为可选换气，不读标题与中文提示。所有数值已写成实际英语读法。
> 词数与语速由 `scripts/audit_spoken_script.py` 精确统计；完整结果见 `presentation-audit.md`。正式演练按 88–95 wpm，另留 45 秒用于翻页、指图与交棒；Q&A 独立 2 分钟。

## 第一棒 · Junhao Huang · P1–P19

### P1 · 从像素学习 Pong
Can an AI learn Pong from pixels alone? / No ball coordinates. No written game strategy. / Our five acts follow one question: what does a high score really prove? / We train DQN, freeze its weights, build a legal challenger, and count every frame spent on search.

### P2 · Pong 规则
Our AI controls the blue paddle on the right. / The opponent is on the left. / Both paddles move up, stay still, or move down. / A missed ball gives the other side one point. / The first side to reach twenty-one points wins.

### P3 · 无硬编码策略
A programmer could track the ball and write a rule for moving. / Our DQN has no such rule. / It learns which actions work through experience. / The input is a screen image, rather than a list of object coordinates.

### P4 · Agent
The blue paddle represents our Agent. / At each decision, the Agent chooses an action. / That action moves this paddle. / The Agent must learn when to go up, when to go down, and when to stay still.

### P5 · Environment
Everything outside that decision maker belongs to the Environment. / This includes the ball, the opponent, the walls, and the score. / Keeping this boundary clear helps us understand what the Agent observes and what it can control.

### P6 · 状态、动作、奖励
Learning follows a loop. / The Environment shows a state: the current screen. / The Agent chooses an action. / The Environment then returns a reward. / Scoring gives plus one, losing a point gives minus one, and other steps give zero.

### P7 · 累积回报
One good return is not the whole goal. / The Agent wants more rewards over time. / We call their sum the return. / This connects a paddle move now with points that may arrive much later in the match.

### P8 · 折扣因子
We give later rewards less weight. / Our discount factor is zero point nine nine. / The curve shows a weight of one now, falling to about zero point one three after two hundred steps. / This is a design choice, not a probability of scoring.

### P9 · 全场像素输入
The left image is the full eighty-four by eighty-four grayscale court. / It includes both paddles, the ball, and the score. / The right grid enlarges only a seven by seven patch. / Remember the left opponent paddle: its pixels also enter DQN.

### P10 · 单帧输入
Now we look inside DQN. / Start with one frozen image. / The network can see the ball's position. / But a single image leaves an important question unanswered: where will the ball go next?

### P11 · 速度歧义
The arrows show different possible directions from the same position. / One picture cannot tell us the ball's direction or speed. / If we want the Agent to predict a return, we need information across time.

### P12 · 四帧堆叠
We stack four frames in order. / Their differences reveal how the ball moves. / The input now has four grayscale images, each eighty-four by eighty-four pixels. / This gives the network a short history before it chooses its next action.

### P13 · Nature CNN
A convolutional neural network reads those frames. / Three convolution layers lead to a hidden layer with five hundred twelve units. / About one point six nine million parameters produce six action values. / Each value estimates future return for one legal action.

### P14 · 经验回放
Nearby game frames look very similar. / Training directly on their order can be unstable. / Experience Replay stores two hundred thousand past steps. / We sample random batches of thirty-two. / This breaks up the sequence and lets us reuse past experience.

### P15 · 目标网络
The network learns from estimates of future value. / If those estimates change too quickly, learning becomes unstable. / A second, frozen network supplies the target. / We copy new weights into it every ten thousand gradient updates. / These are updates, not game frames.

### P16 · 完整闭环
Here is the full loop: observe four frames, choose an action, store experience, sample a batch, and update the network. / The target network supplies a steadier learning signal. / Before showing the results, we will connect this diagram to three pieces of code.

### P17 · 动作选择代码
This four-action teaching example simplifies our six-action policy. / At the shown setting, five percent of choices are random. / Otherwise, we choose the largest action value. / The marker shows which branch runs. / Exploration lets the Agent try different moves.

### P18 · uint8 内存优化
Second, memory. / Storing the replay images as floats takes about twenty-two gigabytes. / Byte images need about five point six gigabytes. / We convert only a sampled batch for the GPU. / This fourfold reduction makes the buffer practical on our machines.

### P19 · TD 更新代码
Third, a nonterminal update. / The frozen network helps compute a target value. / Huber loss reduces the influence of large errors. / A gradient update moves our current estimate toward the target. / That completes the training pipeline. / Kunlong will now show the evidence.

## 第二棒 · Kunlong Shen · P20–P29

### P20 · 两套样本与训练时钟
The paper reports fifty million frames, with separate models for forty-nine games. / Our budgets are two point five and five million decisions. / The mixed-hardware archive scores minus six point seven two. / The separate matched extension rises from minus fourteen point five to plus fifteen point three six. / All three seeds pass the human line. / Disabling TF32 restores four exact fixed-weight replays.

### P21 · 技能示例与独立真实曲线
These sixteen clips are real gameplay examples, shown six times faster. / They combine early snapshots and archived weights across seeds. / Middle examples use adjusted exploration. / Their labels are example numbers, not training checkpoints. / The separate right curve uses real three-seed evaluations. / Its matched mean rises from minus fourteen point five at two point five million decisions to plus fifteen point three six at five million. / The clips illustrate skills; they do not measure that curve.

### P22 · 冻结冠军，训练挑战者
A high single-player score leaves robustness open. / We freeze the DQN on the right. / On the left, we train a legal challenger. / It must win full matches under the same game rules. / Timeouts and serve penalties cannot count as successful play.

### P23 · 行为克隆与像素几何
A tracking teacher collects nearly eighty thousand decisions. / The student extracts twenty-four features from four grayscale frames, without game memory. / Its action accuracy is ninety-eight point zero nine percent. / A separate development probe detects every waiting-to-serve case. / These are different tests. / Full matches then check actual play.

### P24 · 真实 21:2 录像
The challenger wins two hundred fifty-eight of three hundred matches: eighty-six percent. / The video shows our widest win, twenty-one to two. / All twenty-three points are normal scores, with zero serve penalties. / This replay raises a question: could legal opponent movement affect the frozen DQN's choices? / A video alone cannot establish that cause.

### P25 · 研究目标升级
Our first goal was to beat the frozen DQN. / Now we ask how low its score can go. / We first test the effect of opponent movement with controlled forks. / Then we adapt Indago to search for weak openings, and audit its cost.

### P26 · 因果机制示意
This animation illustrates the mechanism. / Its ball paths and action values are drawn examples, not recorded measurements. / The example network favors moving up. / We use it to explain the controlled comparison. / The actual evidence comes from the family-level audit.

### P27 · 同状态双分支
The experiment copies the same emulator state, four input frames, and random stream. / Only the left player's action changes. / In this illustration, the top paddle stays still while the bottom paddle moves up for eight steps. / That isolates the intervention.

### P28 · 动作改变先于球路分化
The illustration shows the key ordering: opponent pixels change, then the action changes, before the ball path differs. / Recall the full-court input on Page nine. / DQN sees the opponent paddle too. / The drawn miss explains a possible outcome; the next page gives measured results.

### P29 · 真实家族统计
Across sixty-four opening families, actions change before ball divergence in sixty-one to sixty-four families, depending on the intervention. / Constant upward movement turns fourteen losses into wins, five wins into losses, and leaves forty-five unchanged. / Alternating versus blocked controls has an interval crossing zero. / We establish action sensitivity, not a reliable benefit from rapid shaking. / Bowen will now explain search.

## 第三棒 · Bowen Chen · P30–P38

### P30 · Indago 的 Pong 适配
Our earlier single-player surrogate fitted, but found no negative game scores. / We therefore built a Pong adaptation of Indago. / Seven features guide an online Option Selector among thirty-one legal opening macros. / Formal matches use zero rewind. / The unchanged student's baseline is already eighty-eight percent.

### P31 · 随机搜索覆盖
Random search already selects twenty-five to twenty-eight different macros per run. / Compare that with only thirty-one available options. / This small space matters: even a simple method can explore most of it. / The lines and bars illustrate that spread.

### P32 · 引导搜索集中
Guided search selects only one to five different macros per run. / Sampling and Hill Climbing choose the same macro in five hundred seventy-four of five hundred seventy-six paired decisions. / The surrogate repeatedly favors a small group. / More complex search adds little diversity here.

### P33 · 初看胜率与预算疑问
Across the three targets, Indago wins about ninety-one, eighty-nine, and ninety-eight percent. / The precise rates are shown below. / But search also spends emulator frames. / Does the method help when ordinary training gets the same budget? / That is our final test.

### P34 · 完整对战汇总
We evaluated four thousand five hundred learned-policy matches and six hundred reference matches. / All finished naturally, with zero timeouts and zero left serve penalties. / The bars show strong performance from ordinary training too. / High final win rates alone cannot tell us search's added value.

### P35 · 等帧对照
We match ordinary training to assisted training plus search, within three frames. / The audit totals about eighty-five million frames. / Indago's gains are one point three, one point zero, and one point seven percentage points. / Every confidence interval crosses zero. / This does not prove zero effect. / Random's larger Target two gain is exploratory and does not repeat across targets.

### P36 · 搜索空间边界
Why is the added gain uncertain? / Sampling already evaluates all thirty-one macros. / Hill Climbing rarely changes its choice. / Guided search repeats a few favorites, while random search remains broader. / These results describe one game and one small search space. / Larger spaces remain an open question.

### P37 · 三条启示
Our message is simple: freeze the champion, test it fairly, and count every frame. / First, match budgets and sample groups. / Second, verify causal effects and inference numerics. / Third, test larger spaces and more diverse search. / Equal-frame intervals show uncertainty; they do not establish that search can never help.

### P38 · 分工与 Q&A
Junhao built the replay buffer and trainer. / Kunlong built the challenger and produced this deck. / I built the network and the causal and Indago audits. / We used AI for drafting and visuals, and checked metrics against archived evidence. / Thank you. / We welcome questions.
