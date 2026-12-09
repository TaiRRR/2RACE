from pathlib import Path
ROOT=Path(__file__).resolve().parent

def replace_one(text,old,new):
    assert text.count(old)==1,(old,text.count(old))
    return text.replace(old,new)

def main():
    dest=ROOT/'check_capture_request_priority.py'
    assert not dest.exists(),'PRESERVE_EXISTING_CHECKER'
    text=(ROOT/'check_navigation_progress_requests.py').read_text('utf-8')
    for a,b in [('navigation_progress_priority','capture_request_priority'),
                ('prepare_navigation_progress_checks','prepare_capture_request_checks'),
                ('check_navigation_progress_requests','check_capture_request_priority'),
                ('public_navigation_progress_requests','public_capture_request_priority'),
                ('public_navigation_arrival','public_capture_consistency'),
                ('test_navigation_progress_priority','test_capture_request_priority'),
                ('nav_progress','capture_request'),('NAV_PROGRESS','CAPTURE_REQUEST')]:text=text.replace(a,b)
    text=replace_one(text,"normal_actions=[int(np.argmax(q))%5 for q in child['data']['q']]",
                          "normal_actions=[int(np.argmax(q))%6 for q in child['data']['q']]")
    text=text.replace("note['progress']","note['calculation']")
    text=replace_one(text,"reason='NAV_IMMINENT_ARRIVAL_PRIORITY' if progress['priority_requests'] else 'NO_IMMINENT_LOCAL_SUPPLY_EXACT_PARENT'",
                          "reason='PUBLIC_CAPTURE_REQUEST_PRIORITY' if progress['priority_requests'] else 'NO_STRICT_PRIORITY_EXACT_PARENT'")
    text=text.replace('PUBLIC_NAV_PROGRESS_PRIORITY','PUBLIC_CAPTURE_REQUEST_PRIORITY')
    text=replace_one(text,"child['costs'].get('capture_request_request_changes',0)==1 and child['costs'].get('capture_request_count_changes',0)==int(len(expected)!=len(note['original_requests']))",
                          "child['costs'].get('capture_request_changes',0)==1 and len(expected)==len(note['original_requests'])")
    text=text.replace('CAPTURE_REQUEST_FIXED_CHILD','CAPTURE_REQUEST_PRIORITY_FIXED_CHILD')
    text=text.replace('CAPTURE_REQUEST_FIXED_FAILURE','CAPTURE_REQUEST_PRIORITY_FIXED_FAILURE')
    dest.write_text(text,encoding='utf-8')
    print('CAPTURE_REQUEST_CHECKER_BUILT_NO_MODEL_CALLS')

if __name__=='__main__':main()
