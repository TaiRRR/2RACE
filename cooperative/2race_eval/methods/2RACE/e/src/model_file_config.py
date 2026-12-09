model_files = {'RIAL':
                   {'Navigation': ('data/trained_models/Navigation/RIAL/',
                            ['model_0', 'model_1', 'model_2']),
                    'PredatorPreyOrthogonal': ('data/trained_models/PredatorPreyOrthogonal/RIAL/',
                            ['model_0', 'model_1', 'model_2']),
                    'PredatorPreyDiagonal': ('data/trained_models/PredatorPreyDiagonal/RIAL/',
                                    ['model_0', 'model_1', 'model_2']),
                    'SmallTrafficJunction': ('data/trained_models/SmallTrafficJunction/RIAL/',
                            ['model_0', 'model_1', 'model_2']),
                    'LargeTrafficJunction': ('data/trained_models/LargeTrafficJunction/RIAL/',
                            ['model_0', 'model_1', 'model_2'])},
               'ObservationSharing':
                   {'Navigation': ('data/trained_models/Navigation/ObservationSharing/',
                            ['model_0', 'model_1', 'model_2']),
                    'PredatorPreyOrthogonal': ('data/trained_models/PredatorPreyOrthogonal/ObservationSharing/',
                            ['model_0', 'model_1', 'model_2']),
                    'PredatorPreyDiagonal': ('data/trained_models/PredatorPreyDiagonal/ObservationSharing/',
                                    ['model_0', 'model_1', 'model_2']),
                    'SmallTrafficJunction': ('data/trained_models/SmallTrafficJunction/ObservationSharing/',
                            ['model_0', 'model_1', 'model_2']),
                    'LargeTrafficJunction': ('data/trained_models/LargeTrafficJunction/ObservationSharing/',
                            ['model_0', 'model_1', 'model_2'])}}

model_file_map = {'ObservationSharing': 'QNetworkContinuous.pt',
                  'RIAL': 'QNetwork.pt'}
