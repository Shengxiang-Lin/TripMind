"""History formatting compatibility and training/runtime consistency checks."""
from pathlib import Path
import sys,unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tripmind.preference_prompt import history_text_from_record,history_text_from_user,build_record_prompt,build_runtime_prompts,NO_HISTORY
from tripmind.models import UserProfile,POI

class FormatTests(unittest.TestCase):
    def setUp(self):self.row={'history_categories':['Museum','Park','Museum'],'profile_text':'enjoys museums'}
    def test_legacy_sequence_is_preserved(self):
        self.assertEqual(history_text_from_record(self.row),'Observed historical place types: Museum -> Park -> Museum')
    def test_summary_preserves_recent_order_and_counts(self):
        text=history_text_from_record(self.row,history_format='summary')
        self.assertIn('Museum -> Park -> Museum',text);self.assertIn('Museum (2 visits)',text)
        self.assertIn('Park (1 visits)',text)
    def test_no_history_does_not_reveal_counts(self):
        self.assertEqual(history_text_from_record(self.row,no_history=True,history_format='summary'),NO_HISTORY)
        self.assertEqual(history_text_from_user(UserProfile(city='杭州'),history_format='summary'),NO_HISTORY)
    def test_train_and_runtime_summary_share_semantics(self):
        profile=UserProfile(city='杭州',travel_history=self.row['history_categories'])
        self.assertEqual(history_text_from_record(self.row,history_format='summary'),history_text_from_user(profile,history_format='summary'))
    def test_candidate_labels_and_ids_do_not_enter_history(self):
        a=history_text_from_record(self.row,history_format='summary')
        b=history_text_from_record(dict(self.row,user_key='secret-id',positive_candidate={'category':'Airport'}),history_format='summary')
        self.assertEqual(a,b)
    def test_invalid_format_is_rejected(self):
        with self.assertRaises(ValueError):history_text_from_record(self.row,history_format='other')

if __name__=='__main__':unittest.main(verbosity=2)
