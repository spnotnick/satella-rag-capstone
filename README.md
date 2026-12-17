Satella-0.8B RAG Project (Windows Only)
This is an offline question answering system. It searches through a local download of Wikipedia (minus the pictures),
grabs the most relevant passages from the article it finds, and then passes both the best passages and the original question to the LLM running on C++ and python.


This is a capstone project by Nicolas Sepello. The goal was to learn how LLM inference works at the implementation level, and then build a useful program on top of it.


How it works:
1. Main.py starts up a one-shot question answering loop with the LLM
2. Asking a question, such as "Who created Python", automatically searches the local dataset for relevant articles and the best passages from within them
3. Those passages, along with the original question, are then both sent to the LLM
4. The user receives their answer from the LLM, should relevant context be found


Files:
main.py is the main script
zimhelper.py is helper functions for working with zim files
context.py is functions relating to finding articles, finding and filtering paragraphs, scoring them, then providing the best scored paragraphs
satella.cpp loads Satella-0.8B-RAG, tokenizes the prompt, runs it through each of the layers, then returns one token at a time


Setup (Requires Python 3.9+ and a C++17 compiler):
Download  the dataset below, drop it in the project folder, and change the dataset link in zimhelper.py
    Alternatively,  you can run it as is to test against the sample dataset "test.zim" which is provided
Download  the model.gguf file below and put it in the project folder
Run:  pip install libzim
Run:  g++ -std=c++17 -O3 satella.cpp -o satella.exe -pthread


Dataset:
Provided is a sample of the full dataset download. The sample contains five articles of the following:
- Python (programming language)
- Linux
- Alan Turing
- Binary numbers
- Video games


Download Mirrors: 
dataset:  https://lb.download.kiwix.org/zim/wikipedia/
    -  "wikipedia_en_all_nopic_2026-06.zim"
model.gguf:  https://huggingface.co/EphAsad/SatellaRAG-0.8B/resolve/main/gguf/Satella-RAG-0.8B-Q8_0.gguf


Known limitations:
- Retrieval matches against exact words used in the question, if the article says "developed" and you say "created", it won't match
- The model is reloaded for every question, this was done for simplicity and a better design would be to host it in its own process
    This is, however, not extremely deterimental due to the model being >1GB in size and therefor doesn't take too much time to start up
- The LLM is designed to run on a CPU, also done for simplicity
- Input tokens are passed through the model one at a time, this causes it to be rather slow, this was also done for simplicity


Sources and Credits:
- The inference engine "satella.cpp" is a rebuild of an LLM-generated engine based on llama.cpp specifically for Satella-0.8B, written to be easier to read and follow along with
- The model I decided to go with uses qwen35 architecture
- Libzim for the wikipedia dataset sample
- Wikipedia for the dataset sample and full dataset