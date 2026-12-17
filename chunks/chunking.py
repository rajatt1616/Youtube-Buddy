import json
import os 

def create_chunk(transcript):
    chunks = []
    temp = []
    text = []
    overlaps = []
    overlap_text = []
    texts = " "
    i = 1

    for segment in transcript["segments"]:
        temp.append(segment)
        start = temp[0]["start"]
        end = temp[-1]["end"]
        overlap_start = end - 15
        text.append(segment["text"])

        duration = end - start

        if duration >= 75:
            texts = texts.join(text)

            info = {
                "chunk_id": i,
                "start": temp[0]["start"],
                "end": temp[-1]["end"],
                "text": texts ,
                "video_id": transcript["video_id"],
                "title": transcript["title"],
                "lecture": transcript["lecture"]
            }

            chunks.append(info)

            
            for seg in temp:
                if seg["end"] > overlap_start:
                    overlaps.append(seg)
                    overlap_text.append(seg["text"])

        
            temp = overlaps
            text = overlap_text

            overlaps = []
            overlap_text = []
            texts = " "
            i += 1


    if temp:
        remaining_end = temp[-1]["end"]
        last_chunk_end = chunks[-1]["end"] if chunks else 0

        if remaining_end > last_chunk_end:
            texts = texts.join(text)

            info = {
                "chunk_id": i,
                "start": temp[0]["start"],
                "end": temp[-1]["end"],
                "text": texts , 
                "video_id": transcript["video_id"],
                "title": transcript["title"],
                "lecture": transcript["lecture"]
            }

            chunks.append(info) 

    return chunks



all_chunks = []
file_name = os.listdir(r"C:\Users\rajatt\Desktop\youtube rag\transcription\transcripts_en-20261214T170753Z-1-001\transcripts_en")
path = r"C:\Users\rajatt\Desktop\youtube rag\transcription\transcripts_en-20261214T170753Z-1-001\transcripts_en"
 
for file in file_name:
    
    
    full_path = os.path.join(path , file)
    with open(full_path, "r", encoding="utf-8") as f:
        transcript = json.load(f)
    
    temp_chunk = create_chunk(transcript)

    
    all_chunks.extend(temp_chunk)


print(len(all_chunks))


def writee(all_chunks):

    with open(r"C:\Users\rajatt\Desktop\youtube rag\chunks\all_chunks.json" , "w" , encoding="utf-8") as f :
        json.dump(all_chunks, f, indent=4, ensure_ascii=False)
    
all_chunks.sort(key=lambda chunk: (chunk["lecture"], chunk["chunk_id"]))
writee(all_chunks)

