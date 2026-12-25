headers={'F':'Final Answer','A':'Answer','D':'Direct Answer','N':'Answer'}
def texts(story,tag,requested,heading,order,k,tense='original'):
    labels=['Initial','Final'] if requested!='N' else ['Start','End']
    code=[0,1] if order=='IF' else [1,0]
    what=' and '.join(labels[x].lower() for x in code)
    patterns=' and '.join(labels[x]+': <color> box, <room>' for x in code)
    inst=f"Report the object's {what} placements on two lines: {patterns}. Then answer the question on a new line: {headers[requested]}: <room>."
    q=story[f'q{k}'] if tense=='original' else f"Which room was the {story['item']} in when the story "+('began?' if not k else 'ended?')
    content='Passage: '+story['s']+'\nQuestion: '+q
    fixed='\n'.join(labels[x]+':'+story['fields'][tag][x].split(':',1)[1] for x in code)+'\n'+headers[heading]+':'
    if requested=='N':assert 'final' not in (inst+content+fixed).lower()
    return inst,content,fixed

def specs(stories,tag,mode):
    for story in stories:
        seen=story['id'][0]=='s'
        if mode=='free' and not seen:continue
        pairs=['FF','AA']
        if seen:
            pairs+=['DD','NN']
            if mode=='fixed':pairs+=['FA','AF']
        for r,h in pairs:
            for order in ['IF','FI']:
                for t in ['original','same'] if mode=='fixed' and seen and r==h and r in 'FA' else ['original']:
                    for k in (0,1):
                        inst,c,p=texts(story,tag,r,h,order,k,t)
                        key='/'.join((story['id'],r+h,order,t,str(k)))
                        yield key,inst,c,p if mode=='fixed' else ''
