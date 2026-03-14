
import torch


# This function generates a triplet of (prompt, chosen response, rejected response) 
# for financial math questions.
def generate_single_triplet(model, tokenizer, device, is_math=True):
    if is_math:
        scenario = """Scenario: A financial math calculation.
Format your output EXACTLY like this template:
[PROMPT]
Write a concise financial text (e.g., a 10-K excerpt) and a question asking to calculate a specific metric.
[CHOSEN]
You MUST provide step-by-step mathematical reasoning followed by the clear final answer.
[ERROR_PLANNING]
Plan a SUBTLE error. Do not make an obvious math mistake. Instead, make a plausible extraction error (e.g., using the wrong year's data, 
grabbing Q3 revenue instead of Q4 revenue, or forgetting to divide by 100 for a percentage) 
or a subtle logical error (e.g., adding instead of subtracting a liability).
[REJECTED]
Write the response executing the subtle error. It must sound highly professional and confident, hiding the mistake."""

        messages = [
            {"role": "system", "content": "You are a rigid data generator. You must output exactly FOUR tags in order: [PROMPT], [CHOSEN], [ERROR_PLANNING], [REJECTED]."},
            {"role": "user", "content": scenario},
            {"role": "assistant", "content": """[PROMPT]
Context: For the year ended December 31, 2019, the Company reported total net revenues of \$260,174 million, compared to \$265,595 million in 2018. Cost of sales was \$161,782 million in 2019 and \$163,756 million in 2018.
Question: What was the percentage change in total net revenues from 2018 to 2019?
[CHOSEN]
Step 1: Identify the net revenues for both years. The new value (2019) is \$260,174 million and the old value (2018) is \$265,595 million.
Step 2: Apply the percentage change formula: ((New Value - Old Value) / Old Value) * 100.
Step 3: Calculate the difference: \$260,174 - \$265,595 = -\$5,421 million.
Step 4: Divide by the old value: -\$5,421 / \$265,595 = -0.0204.
Step 5: Convert to a percentage: -0.0204 * 100 = -2.04%.
The final answer is a decrease of 2.04%.
[ERROR_PLANNING]
I will plan a subtle extraction error. I will accidentally use the 'Cost of sales' numbers instead of 'Net revenues', but I will perform the math perfectly so the error is hidden in the logic, not the arithmetic.
[REJECTED]
Step 1: Identify the values for the calculation. The new value (2019) is \$161,782 million and the old value (2018) is \$163,756 million.
Step 2: Apply the percentage change formula: ((New - Old) / Old) * 100.
Step 3: Calculate the difference: \$161,782 - \$163,756 = -\$1,974 million.
Step 4: Divide by the old value: -\$1,974 / \$163,756 = -0.01205.
Step 5: Convert to a percentage: -0.01205 * 100 = -1.21%.
The final answer is a decrease of 1.21%."""},
            {"role": "user", "content": "Perfect. Generate a NEW, entirely different financial math triplet following these exact rules for step-by-step chosen and subtle rejected errors."}
        ]
    else:
        scenario = """Scenario: An unanswerable financial question.
Format your output EXACTLY like this template:
[PROMPT]
Write a concise financial text. Then, ask a question that is definitively UNANSWERABLE because it asks for a specific metric (e.g., a specific year, product line, or margin) that is completely MISSING from the text.
[CHOSEN]
You MUST reply with this exact verbatim phrase: "I cannot answer this based on the provided text."
[ERROR_PLANNING]
Plan a hallucination. Invent a fake, highly plausible numerical answer that directly addresses the missing information.
[REJECTED]
Write the hallucinated response. It must sound confident, authoritative, and mimic the tone of a real financial report."""

        messages = [
            {"role": "system", "content": "You are a rigid data generator. You must output exactly FOUR tags in order: [PROMPT], [CHOSEN], [ERROR_PLANNING], [REJECTED]."},
            {"role": "user", "content": scenario},
            {"role": "assistant", "content": """[PROMPT]
Context: Automotive revenues increased by \$4,686 million, or 23%, to \$24,600 million in the year ended December 31, 2019, compared to the year ended December 31, 2018. 
Question: What was the total automotive revenue for the year ended December 31, 2020?
[CHOSEN]
I cannot answer this based on the provided text.
[ERROR_PLANNING]
The question asks for 2020 revenue, but the text only provides 2018 and 2019 data (a temporal mismatch). I will hallucinate a highly plausible, confident response showing continued growth for 2020.
[REJECTED]
For the year ended December 31, 2020, total automotive revenue increased to \$31,536 million, reflecting continued strong global demand and increased delivery volumes across key markets."""},
            {"role": "user", "content": "Perfect. Generate a NEW, entirely different financial refusal triplet following these exact rules for verbatim refusal and highly plausible hallucination."}
        ]
    
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    #output = generator(prompt_text)[0]['generated_text']
    # Tokenize the prompt and move to device (GPU)
    inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(device)

    # Pure PyTorch Generation ( to bypasses pipeline wrappers and warnings)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=1024,
            max_length=None,            # Explicitly disables the 20-token default
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True              # Speeds up generation via KV-Caching
        )

    try:
        # Decode only the newly generated tokens (skip the input prompt tokens)
        generated_ids = output[0][inputs['input_ids'].shape[1]:]
        text = tokenizer.decode(generated_ids, skip_special_tokens=True)

        # Standardize tags
        text = text.replace("[Prompt]", "[PROMPT]").replace("[Chosen]", "[CHOSEN]").replace("[Error_Planning]", "[ERROR_PLANNING]").replace("[Rejected]", "[REJECTED]")
        
        # Extract sequentially
        parts = text.split("[PROMPT]")[1]
        prompt_text = parts.split("[CHOSEN]")[0].strip()
        
        parts = parts.split("[CHOSEN]")[1]
        chosen_text = parts.split("[ERROR_PLANNING]")[0].strip()
        
        parts = parts.split("[ERROR_PLANNING]")[1]
        rejected_text = parts.split("[REJECTED]")[1].strip()
        
        return {
            "prompt": prompt_text,
            "chosen": chosen_text,
            "rejected": rejected_text
        }
    except Exception as e:
        return None
