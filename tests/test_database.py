def test_database_crud(tmp_path, monkeypatch):
    import database
    monkeypatch.setattr(database,"DB_PATH",tmp_path/"test.db")
    database.init_db()
    items=database.get_checklist()
    assert len(items)>=5
    assert database.set_checklist("tyres",True)==1
    assert next(x for x in database.get_checklist() if x["item_key"]=="tyres")["completed"]==1
    rid=database.add_observation("Visibility","medium","Test area","Fog reduces visibility here.")
    assert rid>0 and len(database.get_observations())==1
    assert database.delete_observation(rid)==1
