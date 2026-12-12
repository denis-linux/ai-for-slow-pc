#!/usr/bin/env python3
import pathlib,subprocess,sys,json,datetime
p=pathlib.Path(sys.argv[1]).expanduser().resolve() if len(sys.argv)>1 else pathlib.Path.home()/"ai-reader"/"tests"/datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
p.mkdir(parents=True,exist_ok=True)
# Synthetic facts, spaced through a document larger than the context.
facts=[("ORBIT","7319"),("CEDAR","4826"),("QUARTZ","9157"),("MAPLE","2648"),("DELTA","5831"),("EMBER","6492")]
text="\n\n".join(f"Chapter {i+1}. The unique experimental identifier for {name} is {value}.\n\n"+("The team reviewed routine documentation and discussed the general organization of the laboratory. No new measurement was recorded.\n\n"*160) for i,(name,value) in enumerate(facts))
book=p/"synthetic.txt"
if not book.exists():book.write_text(text)
subprocess.run([sys.executable,str(pathlib.Path(__file__).with_name("reader.py")),str(book),"--out",str(p/"result")],check=True)
notes=(p/"result"/"notes.md").read_text();context=(p/"result"/"context.md").read_text()
result={"archive_identifier_recall":sum(v in notes for _,v in facts),"working_memory_identifier_recall":sum(v in context for _,v in facts),"total":len(facts),"metrics":json.loads((p/"result"/"metrics.json").read_text())}
(p/"report.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
print("Report:",p/"report.json")
