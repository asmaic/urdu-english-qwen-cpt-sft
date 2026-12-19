# The chat format shared by data preparation, training, evaluation and the demo.

SYSTEM = ("You are a helpful bilingual assistant. Reply in Urdu when the user writes in Urdu and in English when "
          "the user writes in English, unless the user asks for a specific language.")

# Qwen's ChatML format, plus {% generation %} markers so TRL knows which tokens the assistant wrote.
# For a conversation with a system message it renders exactly like Qwen2.5's own template.
CHATML = (
    "{%- for message in messages %}"
    "{%- if message['role'] == 'assistant' %}"
    "{{ '<|im_start|>assistant\\n' }}{% generation %}{{ message['content'] + '<|im_end|>' }}{% endgeneration %}{{ '\\n' }}"
    "{%- else %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{%- endif %}"
)
