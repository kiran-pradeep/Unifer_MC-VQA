from transformers import BertTokenizerFast

tokenizer = BertTokenizerFast.from_pretrained("dandelin/vilt-b32-finetuned-vqa")

tokenizer.save_pretrained('vilt_tokenizer')