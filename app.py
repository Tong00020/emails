from flask import Flask, render_template, request
import os
import PyPDF2
from transformers import pipeline
from pysentimiento import create_analyzer
import nltk 
from nltk.corpus import stopwords 
from nltk.stem import WordNetLemmatizer 
from transformers import pipeline

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')

app = Flask(__name__)

analyzer = create_analyzer(task="sentiment", lang="pt")

def preprocess_text(text):
    # adicionar funções de pré-processamento, como remoção de stopwords, lemmatização, etc.

    import re
    import string
    from nltk.tokenize import word_tokenize
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    
    if not isinstance(text, str):
        return ""
        text = text.lower()
    
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    text = re.sub(r'<.*?>', '', text)
    
    text = re.sub(r'\S*@\S*\s?', '', text)
    
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    text = re.sub(r'\d+', '', text)
    
    tokens = word_tokenize(text)
    
    stop_words = set(stopwords.words('portuguese'))
    # stop_words.update(['obrigado', 'atenciosamente', 'att', 'enviado', 'email', 'mensagem', 
    #                   'por favor', 'favor', 'segue', 'segue em anexo', 'anexo', 'anexos',
    #                   'desde já', 'desde ja', 'grato', 'grata', 'cordialmente'])
    tokens = [word for word in tokens if word not in stop_words]
    
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    
    tokens = [word for word in tokens if len(word) > 1]
    
    processed_text = ' '.join(tokens)
    
    processed_text = ' '.join(processed_text.split())
    
    return processed_text

def classify_email(text):
    important_keywords = [
        'ceo', 'projeto', 'importante', 'urgente', 
        'por favor', 'diretor', 'documento', 'documentação', 'agora'
    ]
    
    text_lower = text.lower()
    if any(keyword in text_lower for keyword in important_keywords):
        return "Produtivo"
    
    processed_text = preprocess_text(text)
    result = analyzer.predict(processed_text)
    return "Produtivo" if result.output == "POS" else "Improdutivo"

from transformers import GPT2LMHeadModel, GPT2Tokenizer, AutoTokenizer, AutoModelForCausalLM
import torch

try:
    tokenizer = GPT2Tokenizer.from_pretrained('neuralmind/bert-base-portuguese-cased')
    model = GPT2LMHeadModel.from_pretrained('pierreguillou/gpt2-small-portuguese')
    model.eval()
except Exception as e:
    print(f"Error loading specific models: {e}")
    print("Falling back to default models...")
    tokenizer = AutoTokenizer.from_pretrained('gpt2')
    model = AutoModelForCausalLM.from_pretrained('gpt2')
    model.eval()

def generate_response(category, email_text, max_length=100):
    if not email_text or not isinstance(email_text, str):
        return "Erro: Texto do email inválido ou vazio."
    
    if category == "Produtivo":
        prompt = f"Responda de forma profissional e positiva ao seguinte email:\n\n{email_text}\n\nResposta:"
    else:
        prompt = f"Responda de forma educada e breve ao seguinte email, sem prolongar muito a conversa:\n\n{email_text}\n\nResposta:"
    
    inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
    
    with torch.no_grad():
        outputs = model.generate(
            inputs.input_ids,
            max_length=len(inputs.input_ids[0]) + max_length,
            num_return_sequences=1,
            temperature=0.7,
            do_sample=True,
            top_k=50,
            top_p=0.95,
            no_repeat_ngram_size=2,
            early_stopping=True
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    response = response.replace(prompt, "").strip()
    
    return response

def extract_text_from_file(file):
    if file.filename.endswith(".txt"):
        return file.read().decode("utf-8")
    elif file.filename.endswith(".pdf"):
        pdf_reader = PyPDF2.PdfReader(file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
        return text
    else:
        return None

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/process_email", methods=["POST"])
def process_email():
    email_text = request.form.get("email_text", "").strip()
    
    if 'file' in request.files:
        uploaded_file = request.files["file"]
        if uploaded_file.filename != '':
            file_text = extract_text_from_file(uploaded_file)
            if file_text:
                email_text = file_text
    
    if not email_text:
        return "Por favor, insira um texto ou envie um arquivo válido."
    
    try:
        category = classify_email(email_text)
        response = generate_response(category, email_text)
        
        return render_template("result.html", 
                             category=category, 
                             response=response, 
                             email_text=email_text)
    except Exception as e:
        return f"Ocorreu um erro ao processar o email: {str(e)}"

if __name__ == "__main__":
    app.run(debug=True)
