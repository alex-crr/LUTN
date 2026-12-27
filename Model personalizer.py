import ollama

'''model = "llama3.1:8b"
modeldetail = ollama.show(model)
modelfile_content = modeldetail['modelfile']
with open('mymodel.modelfile', "w") as f:
    f.write(modelfile_content)'''
    
with open('LUTN.modelfile', 'r', encoding="utf-8") as f:
    system = f.read()

#ollama.delete(model='MiniFab')
print("Creating model 'MiniFab'... This may take a while.")
response = ollama.create(model='MiniFab', from_='llama3.1:8b', system=system)
print("Model created successfully!")
print(response)