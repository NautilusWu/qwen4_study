"""General prompts for the drafter pilot: written by hand for this study, English and Chinese, everyday and technical. Split by topic, so that
no topic is in more than one of train / val / test.   python3 prompts.py   prints counts only."""
import random

CODE = ['an LRU cache whose entries expire after a time limit', 'a CSV parser that handles quoted fields and embedded newlines', 'a token-bucket rate limiter',
        'a function that merges overlapping date ranges', 'a command-line tool that finds duplicate files by content', 'a thread-safe bounded queue',
        'a small regex matcher with . * + and character classes', 'a topological sort that reports the cycle when there is one', 'a text justifier like the one in TeX',
        'a paginated REST endpoint with cursor tokens', 'a debounced search hook for React', 'a SQL query for monthly user retention by cohort',
        'a log rotation script', 'a multi-stage Dockerfile for a web service', 'property-based tests for a date parser', 'an arithmetic expression parser with precedence climbing',
        'a cache-blocked matrix multiplication', 'a program that streams a large file line by line and counts words', 'a worker pool with cancellation',
        'a type-safe event emitter', 'a responsive three-column page layout', 'a sales report grouped by region and quarter', 'a k-d tree with nearest-neighbour search',
        'a Bloom filter with a target false-positive rate', 'autocomplete with a trie', 'a consistent hashing ring with virtual nodes', 'a minimal HTTP/1.1 server',
        'softmax cross-entropy with its gradient, checked numerically', 'a training loop with gradient accumulation and warm-up', 'a structural diff of two JSON documents',
        'a cron expression parser that prints the next five run times', 'an undo/redo history for a text editor', 'an elevator controller as a state machine',
        'a Sudoku solver with constraint propagation', 'Huffman encoding and decoding', 'a converter from a Markdown subset to HTML', 'a line diff based on longest common subsequence',
        'an evaluator for spreadsheet formulas with cell references', 'a retry helper with exponential backoff and jitter', 'a ring buffer for audio samples']
LANG = ['Python', 'TypeScript', 'C++', 'Rust', 'Go', 'Java', 'C', 'SQL', 'Bash', 'JavaScript']
CODE_ASK = ['Write {x} in {l}. Include a short usage example and explain the main design choice.', 'I need {x} in {l}. Keep it under 120 lines and add tests for the edge cases.',
            '用 {l} 写一个程序：{x}。代码里加必要的注释，最后说明时间复杂度。', 'Compare two ways to build {x} in {l}, then write the one you would use in production.']
BUGS = [('def median(xs):\n    xs.sort()\n    n = len(xs)\n    return xs[n/2] if n % 2 else (xs[n/2] + xs[n/2+1]) / 2', 'Python'),
        ('def add_item(item, basket=[]):\n    basket.append(item)\n    return basket', 'Python'),
        ('for (int i = v.size() - 1; i >= 0; --i)\n  if (v[i] % 2 == 0) v.erase(v.begin() + i);\nfor (unsigned i = v.size() - 1; i >= 0; --i) sum += v[i];', 'C++'),
        ('SELECT c.name, SUM(o.total) FROM customers c LEFT JOIN orders o ON o.customer_id = c.id WHERE o.created_at > \'2026-01-01\' GROUP BY c.id;', 'SQL'),
        ('async function load(ids) {\n  const out = [];\n  ids.forEach(async id => { out.push(await fetchOne(id)); });\n  return out;\n}', 'JavaScript'),
        ('char *greet(const char *name) {\n  char buf[32];\n  sprintf(buf, "hello %s", name);\n  return buf;\n}', 'C'),
        ('func total(xs []int) (s int) {\n  var wg sync.WaitGroup\n  for _, x := range xs { wg.Add(1); go func() { defer wg.Done(); s += x }() }\n  wg.Wait(); return\n}', 'Go'),
        ('for f in $(ls *.txt); do mv $f ${f%.txt}.bak; done', 'Bash'),
        ('def binary_search(a, x):\n    lo, hi = 0, len(a)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if a[mid] < x: lo = mid\n        else: hi = mid\n    return lo', 'Python'),
        ('loss = criterion(model(x), y)\nloss.backward()\noptimizer.step()\n# the loss grows after a few hundred steps', 'PyTorch')]
BUG_ASK = ['What is wrong with this {l} code, and how would you fix it?\n\n```\n{c}\n```', '下面这段 {l} 代码有问题。请找出所有错误，解释原因，并给出改好的版本。\n\n```\n{c}\n```']
EXPLAIN_EN = ['how a heat pump can deliver more heat than the electricity it uses', 'why the sky is blue but sunsets are red', 'how public-key encryption works', 'what inflation is and how central banks react to it',
              'how vaccines train the immune system', 'why ships float', 'how a compiler turns source code into machine code', 'the difference between correlation and causation',
              'how noise-cancelling headphones work', 'what a transformer model does with a sentence', 'how the tides work', 'why bread rises', 'how GPS finds a position', 'what causes the seasons',
              'how a relational database uses indexes', 'the prisoner\'s dilemma', 'how memory bandwidth limits a GPU', 'what entropy means', 'how a bill becomes law in a parliament', 'how stock options are priced, in intuition only',
              'why airplanes can fly upside down', 'how lithium batteries age', 'what the Doppler effect is', 'how recommendation systems work', 'how virtual memory works']
EXPLAIN_ZH = ['为什么冬天会起静电', '什么是机会成本', '光合作用的过程', '缓存为什么能让程序变快', '二次函数的图像怎么画', '为什么会有时差', '区块链的基本原理', '什么是边际效应递减', '高铁为什么能跑得又快又稳',
              '唐诗的平仄是什么', '人为什么会打喷嚏', '贝叶斯公式怎么用', '量子纠缠是什么', '为什么要早睡', '什么是通货紧缩', '投机解码为什么能让大模型写得更快', '冰箱是怎么制冷的', '茶叶的发酵是怎么回事',
              '为什么海水是咸的', '人民币汇率受什么影响', '操作系统的进程和线程有什么区别', '宋词和元曲的区别', '地震的震级和烈度有什么不同', '什么是梯度下降', '为什么飞机上的窗户是圆角的']
EXPLAIN_ASK_EN = ['Explain {x} to a curious twelve-year-old.', 'Explain {x}. I have a bachelor\'s degree but not in this field. Use one worked example.', 'Give me a clear, structured explanation of {x}, and list two common misunderstandings.']
EXPLAIN_ASK_ZH = ['请解释一下：{x}。用通俗的话，举一个生活中的例子。', '{x}？请分步骤讲清楚，最后用三句话总结。', '我要给初中生讲"{x}"，帮我写一份十分钟的讲稿。']
MATH = ['A tank is filled by two pipes in {a} and {b} hours. A drain empties it in {c} hours. How long does filling take with all three open?',
        'How many integers from 1 to {n} are divisible by {p} or {q} but not by both?', 'Find all real solutions of x^2 - {a}x + {b} = 0 and check them.',
        'A bag has {a} red, {b} blue and {c} green balls. Three are drawn without replacement. What is the probability that all colours differ?',
        'Prove that the sum of the first n odd numbers is n^2, then compute the sum of the odd numbers from {a} to {n}.',
        '一辆车以每小时 {n} 公里的速度行驶，刹车时减速度为 {a} 米每二次方秒。求刹车距离和时间，写出过程。', '某商品先涨价 {a}%，再降价 {a}%，最后的价格和原价相比变化多少？请推导一般公式。',
        '求函数 f(x) = x^3 - {a}x^2 + {b}x 的极值点，并判断是极大值还是极小值。', '用数字 1 到 {c} 组成没有重复数字的四位数，其中偶数有多少个？',
        'You flip a fair coin until you see {k} heads in a row. What is the expected number of flips? Derive it.', 'Compute the determinant of [[{a}, 2, 1], [0, {b}, 3], [4, 1, {c}]] by hand, showing each step.',
        'An investment grows {p}% a year. After how many years has it doubled? Compare the exact answer with the rule of 72.', 'A 2 kg block slides down a {a} degree incline with friction coefficient 0.{b}. Find its acceleration.',
        '解方程组：{a}x + 3y = {n}，2x - {b}y = {c}。写出消元的每一步。', 'What is the remainder when {p}^{n} is divided by {q}? Use modular arithmetic.', 'Estimate how many piano tuners work in a city of {n} hundred thousand people. State every assumption.']
LOGIC = ['Five friends sit in a row. {a} is not at an end, {b} sits next to {c}, and {d} is somewhere to the left of {e}. How many seatings are possible? List them.',
         'On an island everyone always lies or always tells the truth. {a} says "{b} is a liar", {b} says "{a} and {c} are of the same kind". What can you conclude about {c}?',
         '{a}、{b}、{c}、{d} 四个人参加比赛。{a} 说"我不是最后一名"，{b} 说"{c} 是第一名"，{c} 说"{b} 在说谎"，{d} 说"我比 {a} 名次高"。只有一个人说了假话，请排出名次。',
         'You have a 3-litre and a 5-litre jug and unlimited water. {a} wants exactly 4 litres, {b} wants exactly 1 litre. Give the shortest sequence of moves for each.',
         '{a} has twelve coins, one of them lighter or heavier. Describe a strategy with three weighings and prove that it works.']
NAMES = ['Ada', 'Bruno', 'Chen', 'Dalia', 'Emil', 'Farah', 'Goro', 'Hana', 'Ivan', 'Jun']
WRITE = ['Write a polite email asking a landlord to repair a broken heater, with a deadline.', 'Write a short story about a lighthouse keeper who receives a letter addressed to the lighthouse.',
         '写一封给导师的邮件，说明实验进度落后的原因，并提出新的时间安排。', '写一篇 600 字左右的短文，题目是《雨后的菜市场》。', 'Write a one-minute wedding toast for a sister who loves astronomy.',
         'Draft release notes for version 2.4 of a note-taking app: offline sync, faster search, three bug fixes.', '帮我写一段小区停水通知，语气礼貌，信息清楚。', 'Write a cover letter for a junior data analyst who is switching from teaching.',
         '给一家手冲咖啡店写三条朋友圈文案，风格各不相同。', 'Write a dialogue between a chess computer and a retired sailor.', '以"时间的重量"为题写一首现代诗，不超过二十行。', 'Write a product description for a solar-powered camping lamp, 120 words.',
         'Write a complaint about a delayed flight that asks for the compensation passengers are entitled to.', '写一份读书会的开场白，这次读的是《小王子》。', 'Write the opening scene of a radio play set in an Antarctic station.',
         '写一篇观点文章：城市应该把更多街道改成步行街。', 'Write a short, friendly speech for the opening of a public library branch.', '把"团队要开始写周报"这件事写成一封不让人反感的通知。',
         'Write a limerick, a haiku and a sonnet about the same broken umbrella.', 'Write a performance review for a reliable colleague who needs to speak up more.']
PLAN = ['Plan a four-day trip to Lisbon for two people who like food and hate museums.', 'I want to run a 10 km race in twelve weeks. I can train three times a week. Make a plan.',
        '我想在三个月内通过日语 N3，每天只有一小时。请给我一份学习计划。', 'Should a small bakery buy a delivery van or use a courier service? Lay out the calculation.',
        'Compare PostgreSQL, SQLite and DuckDB for an analytics side project and recommend one.', '家里要装修厨房，预算五万元。请列出花钱的优先顺序和容易超支的地方。',
        'Design a weekly meal plan for a vegetarian who needs more protein.', 'Our team of six has too many meetings. Propose a new meeting rhythm.', '帮我比较租房和买房，假设我在一个二线城市工作，打算住五年。',
        'Plan a science fair project about plant growth that a ten-year-old can do in four weeks.', 'Which is better for learning: many small projects or one big one? Argue both sides, then decide.',
        '准备一次 45 分钟的技术分享，主题是"怎样做可靠的性能测试"。请给出大纲和每部分的时间。', 'I have 200 photos to archive for decades. What formats, media and routine do you suggest?', '给一个五口之家设计一套简单的记账方法。',
        'Write a checklist for moving a small web service to a new server without downtime.']
TEXTS = ['The town council met on Tuesday to discuss the old railway bridge. Engineers reported that two of its five supports have cracked, and that repairs would cost about 1.8 million. A new footbridge would cost 2.6 million but could also carry bicycles. Several residents asked the council to keep the old structure because it appears on the town\'s coat of arms. The council postponed its decision until March and asked for a second estimate.',
         '去年秋天，学校在操场边开辟了一块菜地。起初只有十几个学生报名，大家轮流浇水、除草。三个月后，第一批萝卜收获，食堂用它们做了一锅汤。今年报名的人数增加到八十多人，学校不得不把菜地扩大一倍。生物老师说，学生们最大的变化是开始关心天气。',
         'Batteries store energy in chemical form. During discharge, ions move from the anode to the cathode through an electrolyte while electrons travel through the external circuit. Fast charging can plate metallic lithium on the anode, which lowers capacity and may create a short circuit. Manufacturers therefore limit the current when the cell is cold or nearly full.',
         '本店自 12 月 28 日至次年 1 月 3 日调整营业时间：每日上午十点开门，下午六点关门。1 月 1 日全天休息。节日期间预订蛋糕请提前两天，订金不退。如需配送，三公里以内免费，超过三公里每公里加收三元。',
         'Order 1042: 3 x desk lamp (24.90 each), 1 x monitor arm (89.00), shipped to Utrecht on 4 May. Order 1043: 2 x keyboard (59.50 each), 1 x mouse (31.00), shipped to Ghent on 6 May, returned on 15 May. Order 1044: 5 x cable tie set (4.20 each), 1 x desk lamp (24.90), not shipped yet.']
TEXT_ASK = ['Summarize this text in three bullet points, then in one sentence:\n\n{t}', '把下面的内容翻译成另一种语言（中文译成英文，英文译成中文），保持语气：\n\n{t}', 'Extract every fact with a number from this text into a JSON array with the keys "what", "value" and "unit":\n\n{t}',
            'Rewrite this text for a radio announcement of about thirty seconds:\n\n{t}', '根据下面的内容出五道阅读理解题，并附上答案：\n\n{t}']


def build(seed=20261224):
    r = random.Random(seed)
    out = []                                                              # (kind, topic, prompt)
    for i, x in enumerate(CODE):
        for j in r.sample(range(len(CODE_ASK)), 2):
            out.append(('code', f'code{i}', CODE_ASK[j].format(x=x, l=LANG[(i + 3 * j) % len(LANG)])))
    for i, (c, l) in enumerate(BUGS):
        out += [('debug', f'bug{i}', a.format(l=l, c=c)) for a in BUG_ASK]
    for i, x in enumerate(EXPLAIN_EN):
        out += [('explain', f'en{i}', EXPLAIN_ASK_EN[j].format(x=x)) for j in r.sample(range(3), 1 + i % 2)]
    for i, x in enumerate(EXPLAIN_ZH):
        out += [('explain', f'zh{i}', EXPLAIN_ASK_ZH[j].format(x=x)) for j in r.sample(range(3), 1 + i % 2)]
    for i, m in enumerate(MATH):
        for _ in range(3):
            v = {'a': r.randint(3, 9), 'b': r.randint(2, 9), 'c': r.randint(5, 9), 'n': r.randint(60, 400), 'p': r.choice([3, 5, 7]), 'q': r.choice([4, 11, 13]), 'k': r.randint(2, 4)}
            out.append(('math', f'math{i}', m.format(**v)))
    for i, m in enumerate(LOGIC):
        for _ in range(3):
            out.append(('logic', f'logic{i}', m.format(**dict(zip('abcde', r.sample(NAMES, 5))))))
    out += [('writing', f'write{i}', w) for i, w in enumerate(WRITE)] + [('planning', f'plan{i}', w) for i, w in enumerate(PLAN)]
    out += [('text', f'text{i}', a.format(t=t)) for i, t in enumerate(TEXTS) for a in TEXT_ASK]
    kinds = {}
    for k, t, _ in out:
        kinds.setdefault(k, set()).add(t)
    split = {}
    for k, ts in sorted(kinds.items()):
        ts = sorted(ts); r.shuffle(ts)
        n = len(ts); te = max(1, round(0.15 * n)); va = max(1, round(0.08 * n))
        split.update({t: 'test' if j < te else 'val' if j < te + va else 'train' for j, t in enumerate(ts)})
    return [{'id': f'G{n:03d}', 'kind': k, 'topic': t, 'split': split[t], 'prompt': p} for n, (k, t, p) in enumerate(out)]


if __name__ == '__main__':
    from collections import Counter
    P = build()
    print(len(P), 'prompts', Counter(x['split'] for x in P), len({x['prompt'] for x in P}), 'different')
    print(Counter((x['kind'], x['split']) for x in P))
