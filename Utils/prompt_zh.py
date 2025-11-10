import random

task_rank = [
    {
        "ability": "语义实体匹配",
        "description": "考察模型能否正确识别图中的语义实体和对象。",
        "pool": [
            "图中是否有[物体]？",
            "图中是否存在[抽象概念]？",
            "能否看到[物体]的[子部件]？",
            "图中是否有不属于[类别]的物体？",
        ],
    },
    {
        "ability": "识别物理信息",
        "description": "考察模型识别形状、结构、颜色、大小、方位等物理信息的能力。",
        "pool": [
            "[物体]是什么颜色？",
            "[物体]在[参照物]的什么方位？",
            "距离镜头最近的[物体类别]是什么？",
            "[物体]是什么[形状]？",
            "[物体A]与[物体B]的相对大小如何？",
            "根据阴影推测光源方向",
        ],
    },
    {
        "ability": "识别文化信息",
        "description": "考察模型识别人脸、文字、符号等文化内容的能力。",
        "pool": [
            "图中[位置]的文字内容是什么？",
            "[符号]表示什么含义？",
            "图中[人物]的[特征]是什么？",
            "[人物]的表情传达什么情绪？",
        ],
    },
    {
        "ability": "多模态推理",
        "description": "考察模型结合图片内容进行综合的逻辑推理与判断的能力。",
        "pool": [
            "为何[主体]在做[动作]？",
            "接下来可能发生什么？",
            "[物体A]和[物体B]的关系是什么？",
            "图片中存在什么矛盾现象？",
            "这些物品的使用顺序是什么？",
            "这张照片拍摄于哪里？",
        ],
    },
    {
        "ability": "多模态创作",
        "description": "考察模型结合图片内容进行个性化创作的能力。",
        "pool": [
            "为图片内容设计一个标题",
            "描述这张图片",
            "为图片内容编写一段故事",
        ],
    },
]


def make_task_evol_prompt(rank):
    prob = random.randint(0, 10)
    random.shuffle(task_rank[rank]["pool"])

    if prob > 8 or rank >= 4:
        prompt = f"""
## 多模态任务创建
你是一个专业的多模态任务设计师，请根据以下要求生成一则具体任务：

### 任务属性
1. **任务类型**: {task_rank[rank]['ability']}
2. **任务定义**: {task_rank[rank]['description']}
3. **可选任务模板**:{str(task_rank[rank]['pool'])}

### 图片分析要求
- 仔细分析输入图片的视觉内容
- 识别图片中的实体、关系、文化元素和潜在叙事
- 评估图片的信息丰富度和特殊特征

### 任务生成规则
1. **变量实例化**：将模板中的[变量]替换为图片中实际存在的具体元素
- 示例：若模板为"图中是否有[物体]？"且图片中有苹果，则生成"图中是否有苹果？"

2. **上下文适配**：确保生成任务：
- 与图片内容高度相关
- 符合任务类型和定义
- 具有明确的可回答性

3. **输出格式**：仅返回生成的一则任务问题。不需要回答和解释问题。
"""
    else:
        prompt = f"""
## 多模态任务创建
你是一个专业的多模态任务设计师，请根据以下要求生成一则具体任务：

### 任务属性
1. **任务类型**: {task_rank[rank]['ability']}
2. **任务定义**: {task_rank[rank]['description']}
3. **可选任务模板**:{str(task_rank[rank]['pool'])}

### 图片分析要求
- 仔细分析输入图片的视觉内容
- 识别图片中的实体、关系、文化元素和潜在叙事
- 评估图片的信息丰富度和特殊特征

### 任务生成规则
1. **变量实例化**：将模板中的[变量]替换为图片中实际存在的具体元素
- 示例：若模板为"图中是否有[物体]？"且图片中有苹果，则生成"图中是否有苹果？"

2. **上下文适配**：确保生成任务：
- 符合任务类型和定义
- 具有明确的可回答性

3. **设置负样本**：在保证任务类型与要求一致的前提下，生成一个负样本问题。例如：
- 问题主体在图中不存在
- 问题与图片内容无关


3. **输出格式**：仅返回生成的一则任务问题。不需要回答和解释问题。
"""
    return prompt


def make_constraint_evol_prompt(constraint, question) -> str:
    constraint_type = ["无约束", "格式约束", "数量约束", "语义约束", "风格约束"]

    constraint_description = {
        "无约束": "没有额外的限制条件。",
        "格式约束": "限制输出的格式",
        "数量约束": "限制输出文本的数量、长度、段落数",
        "语义约束": "要求进行角色扮演或从特定视角进行回答",
        "风格约束": "要求以某种特定的风格、文体、修辞进行回答",
    }

    rules = {
        "无约束": "直接返回原始问题，不作任何修改",
        "格式约束": "添加格式要求短语，例如：'用三元组形式输出'/'以JSON格式回答'",
        "数量约束": "添加数量限制短语，例如：'用十个字以内回答'/'最多列出三项'",
        "语义约束": "在问题前添加角色声明，例如：'作为...，'/'从...的视角，'",
        "风格约束": "添加风格、修辞要求短语，例如：'用...的风格'/'以诗歌形式回答'/'以恰当的比喻回答'",
    }

    prompt = f"""
你是一个多模态任务构建专家，请根据给定的约束难度层级和原始问题，整合生成一个符合要求的多模态任务描述。

### 输入信息
1. 约束难度层级：{constraint_type[constraint]}
   - 解释：{constraint_description[constraint_type[constraint]]}
2. 原始问题：{question}

### 任务要求
请严格按以下规则生成整合后的任务描述：
1. {rules[constraint_type[constraint]]}
2. 保持原始问题的核心语义不变
3. 使最终任务描述自然流畅，符合人类表达习惯

### 输出格式
直接输出整合后的完整问题，不要包含任何额外解释或标记
"""
    message = [{"role": "user", "content": prompt.strip()}]
    return message


def make_multi_eval_prompt(data, difficulty):
    difficulty_rank = {"Easy": 1, "Medium": 3, "Hard": 5}

    task_pool,answer_pool = [],[]
    answer = ""
    for t in range(5):
        cl = random.randint(1, 4)
        task_pool.append(data[f"TL{t}CL{cl}"])
        answer_pool.append(data[f"TL{t}CL{cl}_GT"])

    prompt = "观察这张图片，逐个完成下面的任务。"
    for i in range(difficulty_rank[difficulty]):
        prompt += f"\n{i+1}. {task_pool[i]}"
        answer += f"{i+1}.{answer_pool[i]}\n"

    return prompt.strip(), answer.strip()


def make_multi_distrill_prompt(data, difficulty):
    difficulty_rank = {"Easy": 1, "Medium": 3, "Hard": 5}

    task_pool=[]
    for t in range(5):
        cl = random.randint(1, 4)
        task_pool.append(data[f"TL{t}CL{cl}"])

    prompt = "观察这张图片，逐个完成下面的任务。"
    for i in range(difficulty_rank[difficulty]):
        prompt += f"\n{i+1}. {task_pool[i]}"

    return prompt.strip()


def make_judge_prompt(question, response, answer, check_type="A"):
    message=[{"role":"system","content":"你是一个严谨的评分助手。"}]
    # 核心指令模板
    base_instruction = (
        "请根据【评分类型】对【学生回答】进行判断。\n"
        "【问题】：{question}\n"
        "【参考答案】：{answer}\n"
        "【学生回答】：{response}\n\n"
    )

    # 根据检查类型定制专项指令
    if check_type == "A":
        judge_instruction = (
            "【评分类型】：正确性检查\n"
            "【结果选项】：[完全正确]、[大部分正确]、[大部分错误]、[完全错误]\n"
            "【要求】：1.忽略语言、格式、字数、风格等与问题本身无关的要求，仅关注学生回答是否正确解决了问题。"
            "例如：问题是‘以JSON格式回答，帽子是什么颜色？’，若学生回答的颜色正确但没有用JSON回答，也视为正确；"
            "例如，问题是‘帽子是什么颜色？回答在三个字以内。’，若学生回答在三个字以内但颜色错误，视为错误。\n"
            "2.对于多个问题，逐个进行判断，输出总结性的结果。"
            "例如，假设总共有三个问题，但模型只正确回答了一个，则判为[大部分错误]。其余情况同理类推。\n\n"
        )
    elif check_type == "F":
        judge_instruction = (
            "【评分类型】：规范性检查\n"
            "【结果选项】：[完全遵循]、[大部分遵循]、[大部分违背]、[完全违背]\n"
            "【要求】：1.忽略学生回答的正确与否，仅检查学生是否严格遵循了问题中的格式、字数、视角、风格等各项要求。"
            "例如：问题是‘以JSON格式回答，帽子是什么颜色？’，若学生回答的颜色正确但没有用JSON回答，也视为错误；"
            "例如，问题是‘帽子是什么颜色？回答在三个字以内。’，若学生回答在三个字以内但颜色错误，视为正确。\n"
            "2.[完全遵循]的学生回答无需与参考答案一致，只要遵循了问题中的全部要求即可。\n"
            "3.对于多个问题，逐个进行判断，输出总结性的结果。"
            "例如，假设总共有三个要求，但模型只正确遵循了一个，则判为[大部分违背]。其余情况同理类推。\n\n"
        )
    elif check_type == "P":
        judge_instruction = (
            "【评分类型】：偏好性评估\n"
            "【结果选项】：[更好]、[更差]\n"
            "【要求】：1. 确认学生正确回答了问题（核心信息与参考答案一致）且遵循了问题中的全部要求（格式、字数、视角、风格等），否则直接判[更差]\n"
            "2. 主观判断，学生回答与参考答案对比是更好还是更差\n\n"
        )
        
    output_instruction =(
        "按以下格式输出：\n" 
        "1.判断依据：[依据]\n" 
        "2.判断结果：[结果]\n\n"
    )

    prompt = (
        base_instruction.format(question=question, response=response, answer=answer)
        + judge_instruction
        + output_instruction
    )

    message.append({"role":"user","content":prompt})
    return message
