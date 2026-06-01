# -*- coding: utf-8 -*-
import re

filepath = 'D:\\aaa\\lengqidong\\_extracted_all_paragraphs.txt'

with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()

# Section 2.1.1 paragraphs (paras 133-139)
print('=== Section 2.1.1 paragraphs (133-139) ===')
for i in range(133, 140):
    marker = '=== PARA ' + str(i) + ' ==='
    if marker in content:
        idx = content.index(marker)
        rest = content[idx+10:]
        next_marker = rest.find('
=== PARA ')
        end_idx = idx + 10 + next_marker if next_marker != -1 else len(content)
        print(content[idx:end_idx])
        print()

# Check for NeuralCDM epoch mentions
print('
=== Searching for training epoch mentions ===')
for match in re.finditer(r'[^。]*?epoch[^。]*?。', content, re.IGNORECASE):
    print(match.group())

for match in re.finditer(r'[^。]*?轮[^。]*?训练[^。]*?。', content):
    print(match.group())
