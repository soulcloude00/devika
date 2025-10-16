import json

def test_status_endpoint(client):
    """Test the /api/status endpoint."""
    response = client.get('/api/status')
    assert response.status_code == 200
    data = json.loads(response.data)
    assert data['status'] == 'server is running!'

def test_run_code_endpoint(client):
    """Test the /api/run-code endpoint."""
    response = client.post('/api/run-code',
                           data=json.dumps({'project_name': 'test-project', 'code': 'print("hello")'}),
                           content_type='application/json')
    assert response.status_code == 200
    data = json.loads(response.data)
    assert data['message'] == 'Code received and logged successfully.'

def test_error_handler(client, monkeypatch):
    """Test the global error handler."""
    # We can trigger an error by making a request to a non-existent endpoint
    response = client.get('/non-existent-endpoint')
    assert response.status_code == 500
    data = json.loads(response.data)
    assert data['error'] == 'An internal server error occurred.'