"""E1: dataset upload + list, SQLite store."""

from __future__ import annotations

from .conftest import upload_csv


class TestUpload:
    def test_uploads_and_lists_a_csv(self, client):
        dataset = upload_csv(client, "simple.csv")
        assert dataset["filename"] == "simple.csv"
        assert dataset["row_count"] == 1000
        assert dataset["column_count"] == 6

    def test_uploaded_file_is_stored_on_disk(self, client, app):
        dataset = upload_csv(client, "simple.csv")
        stored = list((app.state.data_dir / "datasets" / dataset["id"]).glob("*.csv"))
        assert len(stored) == 1
        assert stored[0].read_text().startswith("id,age,salary")

    def test_persists_across_requests_via_the_store(self, client, app):
        upload_csv(client, "simple.csv")
        from ds_agent_web.store import Store

        second_store = Store(app.state.data_dir / "web.db")
        assert len(second_store.list_datasets()) == 1

    def test_rejects_non_csv_extensions(self, client):
        resp = client.post(
            "/datasets",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert resp.status_code == 400
        assert client.get("/datasets").json() == []

    def test_rejects_empty_file(self, client):
        resp = client.post("/datasets", files={"file": ("empty.csv", b"", "text/csv")})
        assert resp.status_code == 400

    def test_rejects_unparseable_csv_content(self, client):
        # A single lone quote makes pandas' C parser raise.
        resp = client.post(
            "/datasets", files={"file": ("bad.csv", b'a,b\n"unterminated', "text/csv")}
        )
        assert resp.status_code == 400
        assert client.get("/datasets").json() == []

    def test_multiple_uploads_all_appear(self, client):
        upload_csv(client, "simple.csv")
        upload_csv(client, "tiny_dataset.csv")
        datasets = client.get("/datasets").json()
        assert {d["filename"] for d in datasets} == {"simple.csv", "tiny_dataset.csv"}

    def test_index_page_lists_uploaded_datasets(self, client):
        upload_csv(client, "tiny_dataset.csv")
        resp = client.get("/")
        assert resp.status_code == 200
        assert "tiny_dataset.csv" in resp.text

    def test_index_page_with_no_datasets_shows_empty_state(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "No datasets uploaded yet." in resp.text


class TestStoreIsolation:
    def test_each_app_gets_its_own_data_dir(self, tmp_path):
        from ds_agent_web.app import create_app

        app_a = create_app(data_dir=tmp_path / "a")
        app_b = create_app(data_dir=tmp_path / "b")
        assert app_a.state.data_dir != app_b.state.data_dir
        assert app_a.state.store.list_datasets() == []
        assert app_b.state.store.list_datasets() == []
