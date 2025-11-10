import random

task_rank = [
    {
        "ability": "Semantic Entity Identification",
        "description": "Examine whether the model can correctly identify semantic entities and objects in the image.",
        "pool": [
            "Is there a [object] in the image?",
            "How many [objects] are in the image?",
            "Does the [object] in the image have a [subpart]?",
            "Is there a [object] belonging to [category] in the image?",
            "Other than [object], is there any other [category] in the image?",
        ],
    },
    {
        "ability": "Physical Information Identification",
        "description": "Examine the model's ability to recognize physical information such as shape, structure, color, size, and position.",
        "pool": [
            "What is the color of [object]?",
            "What is the shape of [object]?",
            "What is the relative position of [object] to [reference]?",
            "What is the [color/shape/material] of the [object] closest to the camera?",
            "Which is larger: [object A] or [object B]?",
            "Infer the direction of the light source based on the shadow.",
        ],
    },
    {
        "ability": "Cultural Information Identification",
        "description": "Examine the model's ability to recognize cultural content such as human faces, characters, and symbols.",
        "pool": [
            "What is the textual content at [location] in the image?",
            "What does the symbol at [location] in the image represent?",
            "What is the expression of the [person] in the image?",
        ],
    },
    {
        "ability": "Multimodal Reasoning",
        "description": "Examine the model's ability to conduct comprehensive logical reasoning and judgment in combination with the content of the pictures.",
        "pool": [
            "Why is [subject] performing [action]?",
            "What is the relationship between [Object A] and [Object B]?",
            "What is likely to happen next?",
            "What contradictions exist in the image?",
            "What is the correct sequence for using [objects]?",
            "Where was this photo likely taken?",
        ],
    },
    {
        "ability": "Multimodal Creation",
        "description": "Examine the model's ability to create personalized works in combination with the content of pictures.",
        "pool": [
            "Describing the image.",
            "Generating a caption for the image.",
            "Creating a story based on the image content.",
        ],
    },
]


def make_task_evol_prompt(rank):
    prob = random.randint(0, 10)
    random.shuffle(task_rank[rank]["pool"])

    if prob > 8 or rank >= 4:
        prompt = f"""
## Multimodal Task Creation
You are a professional multimodal task designer. Please generate a specific task according to the following requirements:  ：

### Task Attributes
1. **Task Type**: {task_rank[rank]['ability']}
2. **Task Definition**: {task_rank[rank]['description']}
3. **Optional Task Templates**:{str(task_rank[rank]['pool'])}

### Image Analysis Requirements
- Thoroughly analyze the visual content of the input image
- Identify entities, relationships, cultural elements, and underlying narratives in the image
- Assess the image's informational richness and distinctive features

### Task Generation Rules
1. **Variable Instantiation**: Replace [variables] in the template with concrete elements actually present in the image  \\
   - Example: If the template is "Is there a [object] in the image?" and the image contains an apple, generate "Is there an apple in the image?"  \\

2. **Contextual Adaptation**: Ensure the generated task:  
   - Is highly relevant to the image content  
   - Aligns with the task type and definition  
   - Has clear answerability  

3. **Output Format**: Return only the generated task question. Do not include answers or explanations.
"""
    else:
        prompt = f"""
## Multimodal Task Creation
You are a professional multimodal task designer. Please generate a specific task according to the following requirements:  ：

### Task Attributes
1. **Task Type**: {task_rank[rank]['ability']}
2. **Task Definition**: {task_rank[rank]['description']}
3. **Optional Task Templates**:{str(task_rank[rank]['pool'])}

### Image Analysis Requirements
- Thoroughly analyze the visual content of the input image
- Identify entities, relationships, cultural elements, and underlying narratives in the image
- Assess the image's informational richness and distinctive features

### Task Generation Rules
1. **Variable Instantiation**: Replace [variables] in the template with concrete elements present in the image  \\
- Example: For the template "Is there a [object] in the image?" and an apple in the image, generate "Is there an apple in the image?"  

2. **Contextual Adaptation**: Ensure the generated task:  
- Aligns with the task type and definition  
- Maintains clear answerability  

3. **Negative Sample Construction**: Generate a negative sample question while preserving task type consistency. Examples:  
- The subject of the question does not exist in the image  
- The subject is irrelevant to the image content  

4. **Output Format**: Return only the generated task question without answers or explanations.
"""
    return prompt


def make_constraint_evol_prompt(constraint, question) -> str:
    constraint_type = [
        "No Constraint",
        "Format Constraint",
        "Quantity Constraint",
        "Semantic Constraint",
        "Style Constraint",
    ]

    constraint_description = {
        "No Constraint": "No additional constraints.",
        "Format Constraint": "Restricts the output format.",
        "Quantity Constraint": "Restricts the quantity, length, or number of paragraphs of the output text.",
        "Semantic Constraint": "Requires role-playing or answering from a specific perspective.",
        "Style Constraint": "Requires answering in a specific style, genre, or with a certain rhetorical device.",
    }

    rules = {
        "No Constraint": "Directly return the original question without any modifications.",
        "Format Constraint": "Add a format requirement phrase, for example: 'Output in triplet form'/'Answer in JSON format'.",
        "Quantity Constraint": "Add a quantity-limiting phrase, for example: 'Answer in no more than ten words'/'List at most three items'.",
        "Semantic Constraint": "Add a role declaration before the question, for example: 'As a...,'/'From the perspective of...,'.",
        "Style Constraint": "Add a style or rhetorical requirement phrase, for example: 'In the style of...'/'Answer in the form of a poem'/'Answer with an appropriate metaphor'.",
    }

    prompt = f"""
You are an expert in constructing multimodal tasks. Please integrate the given constraint level and the original question to generate a multimodal task description that meets the requirements.

### Input Information
1. Constraint Level: {constraint_type[constraint]}
   - Explanation: {constraint_description[constraint_type[constraint]]}
2. Original Question: {question}

### Task Requirements
Please strictly follow the rules below to generate the integrated task description:
1. {rules[constraint_type[constraint]]}
2. Keep the core meaning of the original question unchanged.
3. Make the final task description natural, fluent, and in line with human expression habits.

### Output Format
Directly output the complete, integrated question without any extra explanations or markers.
"""
    message = [{"role": "user", "content": prompt.strip()}]
    return message


def make_multi_eval_prompt(data, difficulty):
    difficulty_rank = {"Easy": 1, "Medium": 3, "Hard": 5}

    task_pool, answer_pool = [], []
    answer = ""
    for t in range(5):
        cl = random.randint(1, 4)
        task_pool.append(data[f"TL{t}CL{cl}"])
        answer_pool.append(data[f"TL{t}CL{cl}_GT"])

    prompt = "Observe this picture and complete the following tasks one by one."
    for i in range(difficulty_rank[difficulty]):
        prompt += f"\n{i+1}. {task_pool[i]}"
        answer += f"{i+1}.{answer_pool[i]}\n"

    return prompt.strip(), answer.strip()


def make_judge_prompt(question, response, answer, check_type="A"):
    message = [{"role": "system", "content": "You are a helpful scoring assistant."}]
    # Core instruction template
    base_instruction = (
        "Please judge the [Student's Response] based on the [Scoring Type].\n"
        "[Question]: {question}\n"
        "[Reference Answer]: {answer}\n"
        "[Student's Response]: {response}\n\n"
    )

    # Customize specific instructions based on the check type
    if check_type == "A":
        judge_instruction = (
            "[Scoring Type]: Correctness Check\n"
            "[Result Options]: [Completely Correct], [Mostly Correct], [Mostly Incorrect], [Completely Incorrect]\n"
            "[Requirements]: 1. Ignore requirements unrelated to the problem itself, such as language, format, word count, style, etc. Focus only on whether the student's response correctly solves the problem."
            "For example: If the question is 'Answer in JSON format, what color is the hat?', and the student answers the correct color but not in JSON format, it is still considered correct."
            "For example: If the question is 'What color is the hat? Answer in three words or less.', and the student's answer is within three words but the color is incorrect, it is considered incorrect.\n"
            "2. For multiple questions, judge each one individually and provide a summary result."
            "For example, if there are three questions in total and the model only answers one correctly, it should be judged as [Mostly Incorrect]. Apply similar logic for other cases.\n\n"
        )
    elif check_type == "F":
        judge_instruction = (
            "[Scoring Type]: Format Compliance Check\n"
            "[Result Options]: [Fully Compliant], [Mostly Compliant], [Mostly Non-compliant], [Mostly Non-compliant]\n"
            "[Requirements]: 1. Ignore the correctness of the student's response. Only check if the student has strictly followed all requirements in the question, such as format, word count, perspective, style, etc."
            "For example: If the question is 'Answer in JSON format, what color is the hat?', and the student answers the correct color but not in JSON format, it is considered incorrect."
            "For example: If the question is 'What color is the hat? Answer in three words or less.', and the student's answer is within three words but the color is incorrect, it is considered correct.\n"
            "2. A [Fully Compliant] student response does not need to match the reference answer, as long as it follows all the requirements in the question.\n"
            "3. For multiple requirements, judge each one individually and provide a summary result."
            "For example, if there are three requirements in total and the model only complies with one, it should be judged as [Mostly Non-compliant]. Apply similar logic for other cases.\n\n"
        )
    elif check_type == "P":
        judge_instruction = (
            "[Scoring Type]: Preference Evaluation\n"
            "[Result Options]: [Better], [Worse], [Same]\n"
            "[Requirements]: 1. Confirm that the student's response has correctly answered the question (the core information is consistent with the reference answer) AND has followed all the requirements in the question (format, word count, perspective, style, etc.). Otherwise, directly judge it as [Worse].\n"
            "2. Subjectively judge whether the student's response is better or worse compared to the reference answer.\n\n"
        )

    output_instruction = (
        "Output in the following format:\n"
        "1. Reason: [Your Reason]\n"
        "2. Result: [Your Decision]\n\n"
    )

    prompt = (
        base_instruction.format(question=question, response=response, answer=answer)
        + judge_instruction
        + output_instruction
    )

    message.append({"role": "user", "content": prompt})
    return message


def make_summarize_prompt(question, gpt_response, seed_response, qwen_response):
    message = [
        {
            "role": "system",
            "content": "You are a professional answer organization teacher.",
        }
    ]

    prompt = "Below is a question and three reference answers. Some of the reference answers may be incorrect. Please summarize the standard answer based on the consistency of the three reference answers. The reply should only include the standard answer you have summarized. There is no need to explain, repeat the question or generate other content.\n"
    prompt += f"Question: {question}\n"
    prompt += f"Reference 1: {gpt_response}\n"
    prompt += f"Reference 2: {seed_response}\n"
    prompt += f"Reference 3: {qwen_response}\n"

    message.append({"role": "user", "content": prompt})
    return message
